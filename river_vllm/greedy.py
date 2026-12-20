"""BF16 greedy projection for the dedicated single-GPU River worker."""

import torch
import triton
import triton.language as tl


@triton.jit
def _project(x, weight, scores, ids, ROWS: tl.constexpr, TILES: tl.constexpr):
    tile = tl.program_id(0)
    row = tl.arange(0, ROWS)
    col = tile * 64 + tl.arange(0, 64)
    acc = tl.full((ROWS, 64), 0., tl.float32)
    for start in range(0, 2048, 64):
        k = start + tl.arange(0, 64)
        a = tl.load(x + row[:, None] * 2048 + k[None, :])
        w = tl.load(weight + col[:, None] * 2048 + k[None, :])
        acc = tl.dot(a, tl.trans(w), acc)
    # Compare after rounding to the model's logit dtype. Equal maxima must
    # choose the lowest token ID, including ties across vocabulary tiles.
    y = acc.to(tl.bfloat16).to(tl.float32)
    peak = tl.max(y, 1)
    first = tl.min(tl.where(y == peak[:, None], col[None, :], 2147483647), 1)
    nan = tl.min(tl.where(y != y, col[None, :], 2147483647), 1)
    # Negative IDs give NaNs precedence in the second reduction, as in
    # torch.argmax. All non-NaN scores (including infinities) retain order.
    tl.store(scores + row * TILES + tile, peak)
    tl.store(ids + row * TILES + tile, tl.where(nan < 2147483647, nan - 128256, first))


@triton.jit
def _winner(scores, ids, out, TILES: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, 2048)
    score = tl.load(scores + row * TILES + i, i < TILES, -float("inf"))
    idx = tl.load(ids + row * TILES + i, i < TILES, 2147483647)
    best = tl.max(score, 0)
    winner = tl.min(tl.where((score == best) | (idx < 0), idx, 2147483647), 0)
    tl.store(out + row, tl.where(winner < 0, winner + 128256, winner))


def project_argmax(x, weight):
    """Greedy TP1 head with a 64-column tile and no dense logits buffer."""
    rows, tiles = len(x), 128256 // 64
    scores = x.new_empty((rows, tiles), dtype=torch.float32)
    ids = x.new_empty((rows, tiles), dtype=torch.int32)
    out = x.new_empty((rows,), dtype=torch.int64)
    _project[(tiles,)](x, weight, scores, ids, rows, tiles, num_warps=rows // 16, num_stages=2)
    _winner[(rows,)](scores, ids, out, tiles, num_warps=4)
    return out


def greedy_ids(model, x):
    from vllm import envs
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    from .gptq import RiverGPTQLlamaForCausalLM

    if type(model) is RiverGPTQLlamaForCausalLM and len(x) in (64, 128):
        head, proc = model.lm_head, model.logits_processor
        weight = getattr(head, "weight", None)
        if (
            weight is not None and weight.shape == (128256, 2048) and x.shape == (len(x), 2048)
            and weight.is_contiguous() and x.is_contiguous() and x.is_cuda
            and weight.device == x.device and weight.dtype == x.dtype == torch.bfloat16
            and type(head.quant_method) in (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
            and proc.head_dtype in (None, torch.bfloat16)
            and proc.org_vocab_size == proc.vocab_size == 128256
            and proc.scale == 1 and proc.soft_cap is None and not proc.logits_as_input
            and not envs.VLLM_BATCH_INVARIANT
        ):
            return project_argmax(x, weight)
    return model.compute_logits(x).argmax(-1)
