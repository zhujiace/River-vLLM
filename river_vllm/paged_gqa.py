"""Single-query GQA for full River decode graphs. vLLM still writes the paged KV."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_gqa(query, cache, table, lens, slots, out, stride_q: tl.constexpr,
               stride_table: tl.constexpr, page_stride: tl.constexpr,
               head_stride: tl.constexpr, token_stride: tl.constexpr):
    # The eight KV heads of a row share a block table. Each CTA handles four
    # query heads so each K and V vector is fetched only once for the group.
    group = tl.program_id(0)
    row = group // 8
    head = group % 8
    if tl.load(slots + row) < 0:
        return
    length = tl.load(lens + row)
    h = tl.arange(0, 16)
    d = tl.arange(0, 64)
    offsets = h[:, None] * 64 + d[None, :]
    q = tl.load(query + row * stride_q + head * 256 + offsets, h[:, None] < 4, 0)
    peak = tl.full([16], -float("inf"), tl.float32)
    total = tl.full([16], 0, tl.float32)
    acc = tl.full([16, 64], 0, tl.float32)
    for start in range(0, length, 32):
        token = start + tl.arange(0, 32)
        page = tl.load(table + row * stride_table + token // 16, token < length, 0)
        base = page * page_stride + head * head_stride + (token % 16) * token_stride
        ptr = cache + base[:, None] + d[None, :]
        k = tl.load(ptr, token[:, None] < length, 0.)
        v = tl.load(ptr + 64, token[:, None] < length, 0.)
        logits = tl.dot(q, tl.trans(k)) * (0.125 * 1.4426950408889634)
        logits = tl.where(token[None, :] < length, logits, -float("inf"))
        next_peak = tl.maximum(peak, tl.max(logits, 1))
        weights = tl.exp2(logits - next_peak[:, None])
        rescale = tl.exp2(peak - next_peak)
        total = total * rescale + tl.sum(weights, 1)
        acc = tl.dot(weights.to(tl.bfloat16), v, acc * rescale[:, None])
        peak = next_peak
    tl.store(out + group * 256 + offsets, acc / tl.maximum(total[:, None], 1.), h[:, None] < 4)


def paged_decode(layer, query, key, value, kv_cache, attn_metadata, output,
                 output_scale=None, output_block_scale=None):
    meta = attn_metadata
    batch = query.shape[0]
    if (query.shape != (batch, 32, 64) or query.stride()[1:] != (64, 1)
            or query.dtype != torch.bfloat16 or kv_cache.dtype != query.dtype
            or kv_cache.shape[1:] != (8, 16, 128) or kv_cache.stride(-1) != 1
            or not output.is_contiguous() or output.shape != query.shape or output.dtype != query.dtype
            or output_scale is not None or output_block_scale is not None
            or meta.max_query_len != 1 or meta.block_table.stride(1) != 1
            or not meta.seq_lens.is_contiguous() or not meta.slot_mapping.is_contiguous()):
        raise ValueError("Expected single-token River GQA with BF16 paged KV and 16-token blocks")
    _paged_gqa[(batch * 8,)](query, kv_cache, meta.block_table, meta.seq_lens, meta.slot_mapping,
                              output, query.stride(0), meta.block_table.stride(0),
                              *kv_cache.stride()[:3], num_warps=1, num_stages=2)
    return output


@contextmanager
def decode_attention(body, capacity):
    """Limit the override to graph capture/warmup. No global changes to vLLM."""
    with ExitStack() as stack:
        if capacity >= 64:
            for layer in body.layers:
                attn = layer.self_attn.attn
                impl = attn.impl
                if (impl.scale != 0.125 or impl.alibi_slopes is not None
                        or impl.sliding_window not in (None, (-1, -1), [-1, -1])
                        or impl.logits_soft_cap not in (0, None)
                        or attn.attn_backend.forward_includes_kv_cache_update):
                    raise ValueError("River paged decode needs standard causal GQA and separate KV updates")
                stack.enter_context(patch.object(impl, 'forward', paged_decode))
        yield
