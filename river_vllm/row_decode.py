"""Immediate per-token exits. Keep attention, positions and paged KV in vLLM row order."""
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from vllm.forward_context import get_forward_context
from vllm.utils import torch_utils

from .conditional_decode import normalize_for_cosine
from .hetero import IndexedProjection, extension
from .ifelse_bridge import conditional_capture
from .latched import LatchedDecode, cosine_scores
from .paged_gqa import decode_attention


@triton.jit(do_not_specialize=['threshold', 'depth'])
def _route(scores, slots, depths, rows, counts, flags, threshold, depth,
           B: tl.constexpr, BLOCK: tl.constexpr, RESET: tl.constexpr):
    i = tl.arange(0, BLOCK)
    valid = tl.load(slots + i, i < B, other=-1) >= 0
    score = tl.load(scores + i, i < B, other=0).to(tl.float32)
    if RESET:
        d = tl.full((BLOCK,), 16, tl.int32)
    else:
        d = tl.load(depths + i, i < B, other=0)
    d = tl.where(valid, tl.where((d == 16) & (score > threshold), depth, d), 0)
    tl.store(depths + i, d, i < B)
    high = d == 16
    low = (i < B) & ~high
    nh = tl.sum(high.to(tl.int32), 0)
    nl = tl.sum((valid & low).to(tl.int32), 0)
    offset = ((nh + 15) // 16) * 16
    # Compact with stable ranks, keeping padding out of the voting population.
    ranks = tl.cumsum(high.to(tl.int32), 0)
    indices = tl.where(high, ranks - 1, offset + i - ranks)
    tl.store(rows + indices, i, i < B)
    tl.store(rows + i, -1, (i >= nh) & (i < offset))
    tl.store(rows + offset + B - nh + i, -1, i < ((B+15)//16+2)*16 - (offset+B-nh))
    tl.store(counts, nh)
    tl.store(counts + 1, B - nh)
    tl.store(flags, nh == 0)
    tl.store(flags + 1, nl == 0)


class Plan:
    def __init__(self, slots):
        self.slots = slots
        self.depths = torch.empty_like(slots, dtype=torch.int32)
        self.rows = slots.new_empty(((len(slots)+15)//16+2)*16, dtype=torch.int32)
        self.counts = slots.new_empty(2, dtype=torch.int32)
        self.flags = slots.new_empty(2, dtype=torch.bool)
        self.all_low, self.all_high = self.flags.unbind()

    def update(self, scores, threshold, depth):
        _route[(1,)](scores, self.slots, self.depths, self.rows, self.counts, self.flags,
                     threshold, depth, len(scores), max(64, triton.next_power_of_2(len(scores))),
                     depth == 1, num_warps=1)


class MixedLayer:
    def __init__(self, layer, *, compact_bf16=False):
        self.layer = layer
        attn = layer.self_attn
        self.qkv = IndexedProjection(attn.qkv_proj, layer.quant_attn.qkv_proj)
        self.o = IndexedProjection(attn.o_proj, layer.quant_attn.o_proj)
        self.gate_up = IndexedProjection(layer.mlp.gate_up_proj, layer.quant_mlp.gate_up_proj,
                                         compact_bf16=compact_bf16)
        self.down = IndexedProjection(layer.mlp.down_proj, layer.quant_mlp.down_proj)

    def __call__(self, positions, hidden, residual, plan, *, tail=False, out=None):
        layer = self.layer
        attn = layer.self_attn
        x, residual = layer.input_layernorm(hidden, residual)
        qkv = self.qkv(x, plan, tail=tail)
        q, k, v = qkv.split((attn.q_size, attn.kv_size, attn.kv_size), dim=-1)
        q, k = attn.rotary_emb(positions, q, k)
        x = self.o(attn.attn(q, k, v), plan, tail=tail)
        x, residual = layer.post_attention_layernorm(x, residual)
        if tail:
            return layer.quant_mlp(x), residual
        gate_up = self.gate_up(x, plan)
        return self.down(gate_up, plan, gated=True, out=out), residual


class RowDecode(LatchedDecode):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        body = self.body
        # This checkpoint clones both norm sets and all exit weights. Check before sharing.
        for i, layer in enumerate(body.layers[1:], 1):
            for a, b in ((layer.input_layernorm, layer.quant_input_layernorm),
                         (layer.post_attention_layernorm, layer.quant_post_attention_layernorm),
                         (body._norm_for(i), body.norm)):
                if not torch.equal(a.weight, b.weight) or a.variance_epsilon != b.variance_epsilon:
                    raise ValueError("The heterogeneous graph requires identical River RMSNorm weights")
        extension()
        compact = getattr(body.config, "river_compact_bf16", False)
        self.mixed = [None] + [self.make_projection(layer, compact) for layer in body.layers[1:]]
        self.row_depths = {}
        self.stream_policy = getattr(body.config, "river_stream_policy", "off")
        self.streams = None
        if self.stream_policy != "off":
            from .streams import DualStream
            self.streams = DualStream(body.embed_tokens.weight.device)

    def make_projection(self, layer, compact):
        return MixedLayer(layer, compact_bf16=compact)

    def warm(self, positions, ids):
        super().warm(positions, ids)
        slots = next(iter(get_forward_context().slot_mapping.values()))
        plan = Plan(slots)
        scores = torch.zeros_like(ids, dtype=torch.bfloat16)
        for d in (1, 2):
            plan.update(scores, self.rounded_threshold, d)
        x = self.body.embed_input_ids(ids)
        with decode_attention(self.body, len(ids)):
            self.mixed[1](positions, x, torch.zeros_like(x), plan)
            if self.streams:
                self.streams.prepare(torch.cuda.current_stream(ids.device))
                # Warm the side stream and both fixed sub-batch shapes.
                for balanced in ([False, True] if self.stream_policy == "adaptive" else [False]):
                    cap = len(ids)//2 if balanced else len(ids)
                    plan.rows.fill_(-1)
                    plan.rows[:cap] = torch.arange(cap, device=ids.device)
                    plan.depths.fill_(16)
                    self.streams.run(self.body.layers[1], positions, x.clone(), torch.zeros_like(x),
                                     plan, torch.empty_like(x), balanced=balanced)

    def low_layer(self, index, positions, x, r, plan):
        if len(positions) == 64:
            return self.mixed[index](positions, x, r, plan, tail=True)
        return self.body.layers[index]._forward_quant(positions, x, r)

    def forward(self, positions, ids, output, selected_depth):
        slots = next(iter(get_forward_context().slot_mapping.values()))
        plan = Plan(slots)
        self.row_depths[len(ids)] = plan.depths
        body = self.body

        def choose(flag, yes, no):
            handle = dispatch.new_handle()
            dispatch.set_handle(handle, flag)
            dispatch.capture_if_else(handle, yes, no)

        def finish(hidden, residual):
            output.copy_(body.norm(hidden, residual)[0])

        def step(depth, hidden, residual, before):
            if depth == body.end_layer:
                finish(hidden, residual)
                return
            after, scores = cosine_scores(hidden, residual, before)
            plan.update(scores, self.rounded_threshold, depth)

            def tail():
                x, r = hidden, residual
                for i in range(depth, body.end_layer):
                    x, r = self.low_layer(i, positions, x, r, plan)
                finish(x, r)

            def advance():
                # Both graph branches must publish their results at the same addresses.
                # Scatter Down directly into the join buffer. Fused RMSNorm normally
                # updates residual in place, so copying it back is then a no-op.
                x = torch.empty_like(hidden)

                def run(mixed):
                    if mixed:
                        _, res = self.mixed[depth](positions, hidden, residual, plan, out=x)
                    else:
                        h, res = body.layers[depth](positions, hidden, residual)
                        x.copy_(h)
                    residual.copy_(res)

                def mixed_dispatch():
                    if self.streams is None or depth > (2 if self.stream_policy == "adaptive" else 1):
                        run(True)
                        return
                    balanced = depth == 2
                    cap = len(ids)//2 if balanced else len(ids)
                    nh = plan.counts[0]
                    fits = ((nh > cap-16) & (nh <= cap)) if balanced else nh >= cap-8
                    choose(fits, lambda: self.streams.run(body.layers[depth], positions, hidden,
                                                          residual, plan, x, balanced=balanced),
                           lambda: run(True))

                choose(plan.all_high, lambda: run(False), mixed_dispatch)
                step(depth+1, x, residual, after)

            choose(plan.all_low, tail, advance)

        root = torch.cuda.current_stream(ids.device)
        if self.streams:
            self.streams.prepare(root)
        with (patch.object(torch_utils, 'current_stream', return_value=root),
              decode_attention(body, len(ids)), conditional_capture(self.pool) as dispatch):
            x = body.embed_input_ids(ids)
            before = normalize_for_cosine(x, self.epsilon)
            h, r = body.layers[0](positions, x, None)
            step(1, h, r, before)
        selected_depth.copy_(plan.depths.max())
