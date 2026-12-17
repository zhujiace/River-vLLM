"""Two independent precision queues inside a V2 single-token decode graph."""
from copy import copy

import torch
import triton
import triton.language as tl
from vllm.forward_context import get_forward_context, override_forward_context


@triton.jit
def _scatter(rows, y, r, out, residual, WIDTH: tl.constexpr):
    i = tl.program_id(0)
    dst = tl.load(rows+i)
    if dst >= 0:
        j = tl.arange(0, WIDTH)
        tl.store(out + dst*WIDTH+j, tl.load(y + i*WIDTH+j))
        tl.store(residual + dst*WIDTH+j, tl.load(r + i*WIDTH+j))


def _context(name, slots, indices=None):
    # Redirect both the separate vLLM KV writer and the paged GQA reader.
    # Neither this metadata nor the private views escape capture/warmup.
    ctx = copy(get_forward_context())
    meta = copy(ctx.attn_metadata[name])
    if indices is not None:
        meta.block_table = meta.block_table.index_select(0, indices)
        meta.seq_lens = meta.seq_lens.index_select(0, indices)
    meta.slot_mapping = slots
    ctx.attn_metadata = {name: meta}
    ctx.slot_mapping = {name: slots}
    return override_forward_context(ctx)


def _select(ids, slots, pos, hidden, residual):
    ix = ids.clamp_min(0)
    mapped = torch.where(ids >= 0, slots.index_select(0, ix), -1)
    return (mapped, ix, pos.index_select(0, ix), hidden.index_select(0, ix),
            residual.index_select(0, ix))


def _publish(ids, y, r, out, residual):
    if not all(x.is_contiguous() for x in (y, r, out, residual)) or y.shape[1] != 2048:
        raise ValueError("Expected contiguous TP1 Llama-3.2-1B hidden states")
    _scatter[(len(ids),)](ids, y, r, out, residual, 2048)


class DualStream:
    """Layer barriers keep all sampling and scheduling at the V2 token boundary."""
    def __init__(self, device):
        self.other = torch.cuda.Stream(device=device)

    def prepare(self, root):
        while self.other.cuda_stream == root.cuda_stream:
            self.other = torch.cuda.Stream(device=root.device)

    def run(self, layer, pos, hidden, residual, plan, out, *, balanced):
        # Stable order in Plan.rows. The caller tests the two capacities
        # on device before entering this graph. BF16 is padded to 16 rows.
        b = len(pos)
        cap = b//2 if balanced else b
        low = plan.rows[cap:cap+(b-cap+15 if balanced else 8)]
        high = plan.rows[:cap]
        name = layer.self_attn.attn.layer_name
        main = torch.cuda.current_stream(pos.device)
        # Gather W4 inputs before the dense BF16 path mutates the residual.
        slots, ix, p, x, r = _select(low, plan.slots, pos, hidden, residual)
        self.other.wait_stream(main)
        with torch.cuda.stream(self.other), _context(name, slots, ix):
            y, lr = layer._forward_quant(p, x, r)
        if balanced:
            hs, hi, hp, hx, hr = _select(high, plan.slots, pos, hidden, residual)
            with _context(name, hs, hi):
                h, hr = layer(hp, hx, hr)
            _publish(high, h, hr, out, residual)
        else:
            # Dense BF16 padding avoids a second gather. Only the high rows
            # own valid KV slots. Overwrite inactive outputs after the join.
            hs = torch.where(plan.depths == 16, plan.slots, -1)
            with _context(name, hs):
                h, _ = layer(pos, hidden, residual)
            out.copy_(h)
        main.wait_stream(self.other)
        _publish(low, y, lr, out, residual)
