"""SM86 W4A4 graph queues for River Llama 3.2 1B, BF16 prefill, TP1."""

import ctypes as ct
from functools import cache
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load
from vllm import envs
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.utils import torch_utils

from . import row_decode
from .conditional_decode import normalize_for_cosine
from .hetero import pack_weights
from .ifelse_bridge import load_extension
from .latched import cosine_scores
from .paged_gqa import decode_attention
from .streams import DualStream, _context, _publish, _select


@cache
def prepare():
    bridge = load_extension()
    path = load(
        "river_queue_ops",
        sources=[str(Path(__file__).with_name("queue_ops.cu"))],
        is_python_module=False,
        extra_cuda_cflags=["-O3", "-std=c++17"],
    )
    lib = ct.CDLL(path)
    for fn in (lib.queue_mixed, lib.queue_tail):
        fn.argtypes = [ct.c_void_p] * 11 + [ct.c_int] * 7
        fn.restype = ct.c_int
    lib.queue_norm_tail.argtypes = [ct.c_void_p] * 9 + [ct.c_int] * 4 + [ct.c_float]
    lib.queue_norm_tail.restype = ct.c_int
    lib.launch_route.argtypes = [ct.c_void_p] * 6 + [ct.c_float, ct.c_int, ct.c_uint64, ct.c_int]
    lib.launch_route.restype = ct.c_int
    return bridge, lib


# (K, N, rows) -> (warps, output tiles) for pure INT4, then
# (family, warps, tile code) for general, short INT4 and short BF16 queues.
# Keep K reduction order stable across the small and general mixed kernels.
TUNING = {
    (2048, 3072, 64): ((4, 11), (0, 4, 212), (1, 4, 212), (2, 4, 122)),
    (2048, 2048, 64): ((8, 22), (0, 8, 212), (1, 8, 414), (2, 8, 122)),
    (2048, 16384, 64): ((2, 12), (0, 2, 212), (1, 2, 424), (2, 2, 122)),
    (8192, 2048, 64): ((8, 22), (0, 8, 224), (1, 8, 414), (0, 8, 414)),
    (2048, 3072, 128): ((4, 24), (0, 4, 244), (1, 4, 424), (0, 4, 244)),
    (2048, 2048, 128): ((4, 24), (0, 4, 224), (1, 4, 244), (0, 4, 424)),
    (2048, 16384, 128): ((2, 24), (0, 2, 224), (1, 2, 424), (2, 2, 144)),
    (8192, 2048, 128): ((4, 24), (0, 4, 224), (1, 4, 244), (0, 4, 424)),
}


def repack(q, s, k, n):
    # In Marlin each int holds two N columns separated by 8 and four K values.
    assert q.shape == (k // 16, n * 2) and s.shape == (k // 128, n)
    v = q.reshape(k // 16, n // 64, 32, 4).permute(1, 3, 0, 2).reshape(n // 16, k // 16, 8, 4)
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], device=q.device, dtype=q.dtype)
    z = ((v[..., None] >> shifts) & 15) ^ 8
    # [N16,K16,N8,4,N-half,K-half,2] -> [N16,K32,N8,K8,N-half,8]
    z = z.view(n // 16, k // 32, 2, 8, 4, 2, 2, 2).permute(0, 1, 3, 2, 6, 5, 4, 7)
    packed = (
        z.reshape(n // 16, k // 32, 32, 2, 8) << (torch.arange(8, device=q.device, dtype=q.dtype) * 4)
    ).sum(-1, dtype=torch.int32)
    return packed.contiguous(), s.view(-1, 8, 8).transpose(1, 2).contiguous().view_as(s)


def _norm_layout(x, residual, weight):
    return (
        x.is_cuda and x.dtype == torch.bfloat16 and x.shape == residual.shape
        and weight.shape == (2048,)
        and all(t.device == x.device and t.dtype == x.dtype and t.is_contiguous()
                and t.data_ptr() % 16 == 0 for t in (x, residual, weight))
    )


class Projection:
    """Shared striped BF16 and GPTQ layouts for all dispatch sizes."""

    def __init__(self, high, low, *, tail_only=False):
        w = high.weight
        n, k = w.shape
        if (
            (k, n, 64) not in TUNING
            or w.dtype != torch.bfloat16
            or low.scales.dtype != w.dtype
            or low.qweight.dtype != torch.int32
            or low.qweight.shape != (k // 16, n * 2)
            or low.scales.shape != (k // 128, n)
        ):
            raise ValueError("Expected River 1B BF16 + GPTQ G128 with Marlin packing")
        self.n, self.k = n, k
        self.lib = prepare()[1]

        def stripe(t):
            return t.view(n // 256, 16, t.shape[1], -1).transpose(1, 2).contiguous()

        # An exclusive online worker runs the trunk with the native BF16
        # weights. Its low-precision graph never consumes a second BF16 layout.
        self.high = None if tail_only else stripe(pack_weights(w, low.qweight)[0])
        q, scale = repack(low.qweight, low.scales, k, n)
        self.low = stripe(q)
        self.scale = scale.view(k // 128, n // 256, 256).transpose(0, 1).contiguous()

    def __call__(self, x, plan, tail, *, gated=False, out=None, normalize=None):
        b, k, n = len(x), self.k, self.n
        if (
            x.shape != (b, k * (1 + int(gated)))
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or b not in ((16, 32, 48, 64, 96, 128, 192, 256, 512) if tail else (64, 128))
        ):
            raise ValueError("Unsupported INT4 queue activation")
        tuning = TUNING[k, n, 64 if b <= 64 else 128]
        if tail:
            family = 1
            warps, code = tuning[0]
            # Smaller N tiles increase occupancy for the wide FFN projection.
            if b == 128 and n == 16384:
                code = 22
            if b % (16 * (code // 10)):
                code = 10 + code % 10
            # Short homogeneous queues on SM86 need more independent CTAs.
            # Keep the warp reduction order and all mixed paths unchanged.
            if (b in (32, 96) and n == 2048) or (b == 48 and n == 3072):
                code = 12
            fn = self.lib.queue_tail
            hi = rows = counts = None
        else:
            if self.high is None:
                raise ValueError("A tail-only projection cannot execute mixed rows")
            branch = 2 if getattr(plan, "small", False) else 3 if getattr(plan, "late", False) else 1
            family, warps, code = tuning[branch]
            fn = self.lib.queue_mixed
            hi = x.new_empty((b + 16, k))
            rows, counts = plan.rows, plan.counts
        size = b if tail else b + 16
        lo = x.new_empty((size, k // 2))
        scale = x.new_empty((size, k // 32), dtype=torch.float32)
        y = x.new_empty((b, n)) if out is None else out
        if y.shape != (b, n) or not y.is_contiguous() or y.dtype != x.dtype:
            raise ValueError("Invalid projection output")
        if normalize is not None:
            residual, norm = normalize
            if not tail or gated or k != 2048 or not _norm_layout(x, residual, norm.weight):
                raise ValueError("Expected a BF16 residual and a 2048-wide tail projection")
            fn = self.lib.queue_norm_tail
            args = [x, residual, norm.weight, self.low, self.scale, lo, scale, y]
            params = (b, n, warps, code, norm.variance_epsilon)
        else:
            args = [x, self.high, self.low, self.scale, rows, counts, hi, lo, scale, y]
            params = (b, k, n, family, gated, warps, code)
        rc = fn(
            torch.cuda.current_stream().cuda_stream,
            *[v.data_ptr() if v is not None else None for v in args],
            *params,
        )
        if rc:
            raise RuntimeError(f"Queue projection failed with CUDA status {rc}")
        return y


class QueueLayer:
    def __init__(self, layer, *, tail_only=False):
        self.layer = layer
        a, q = layer.self_attn, layer.quant_attn
        self.qkv = Projection(a.qkv_proj, q.qkv_proj, tail_only=tail_only)
        self.o = Projection(a.o_proj, q.o_proj, tail_only=tail_only)
        self.gate_up = Projection(layer.mlp.gate_up_proj, layer.quant_mlp.gate_up_proj, tail_only=tail_only)
        self.down = Projection(layer.mlp.down_proj, layer.quant_mlp.down_proj, tail_only=tail_only)
        self.fuse_norm = tail_only and not envs.VLLM_BATCH_INVARIANT

    def _normalized(self, op, norm, x, residual, plan, tail):
        if (self.fuse_norm and tail and residual is not None and type(norm) is RMSNorm
                and norm.pass_weight_add and norm.variance_size_override is None
                and _norm_layout(x, residual, norm.weight)):
            return op(x, plan, tail, normalize=(residual, norm)), residual
        x, residual = norm(x, residual)
        return op(x, plan, tail), residual

    def __call__(self, positions, hidden, residual, plan=None, *, tail=False, out=None):
        layer = self.layer
        a = layer.self_attn
        qkv, r = self._normalized(self.qkv, layer.input_layernorm, hidden, residual, plan, tail)
        q, k, v = qkv.split((a.q_size, a.kv_size, a.kv_size), -1)
        q, k = a.rotary_emb(positions, q, k)
        x = self.o(a.attn(q, k, v), plan, tail)
        gu, r = self._normalized(self.gate_up, layer.post_attention_layernorm, x, r, plan, tail)
        return self.down(gu, plan, tail, gated=True, out=out), r


class QueueDecode(row_decode.RowDecode):
    def __init__(self, body, *args, **kwargs):
        if torch.cuda.get_device_capability(body.embed_tokens.weight.device) < (8, 0):
            raise ValueError("W4A4 queue kernels require Ampere or newer")
        self.policy = body.config.river_queue_policy
        prepare()
        super().__init__(body, *args, **kwargs)

    def make_projection(self, layer, compact):
        return QueueLayer(layer)

    def warm(self, positions, ids):
        super().warm(positions, ids)
        if self.policy == "streams":
            self.pair = DualStream(ids.device)
            h = self.body.embed_input_ids(ids)
            _publish(
                torch.arange(16, dtype=torch.int32, device=ids.device),
                h,
                h,
                torch.empty_like(h),
                torch.empty_like(h),
            )

    def forward(self, positions, ids, output, selected_depth):
        b = len(ids)
        assert b in (64, 128)
        slots = next(iter(get_forward_context().slot_mapping.values()))
        plan = row_decode.Plan(slots)
        self.row_depths[b] = plan.depths
        body = self.body
        main = torch.cuda.current_stream(ids.device)
        bridge, lib = prepare()
        if self.policy == "streams":
            self.pair.prepare(main)
        with patch.object(torch_utils, "current_stream", return_value=main), decode_attention(body, b):
            graph = bridge.Capture(self.pool)

            def finish(x, r):
                output.copy_(body.norm(x, r)[0])
                selected_depth.copy_(plan.depths.max())

            def step(i, x, r, before):
                if i == body.end_layer:
                    return finish(x, r)
                after, scores = cosine_scores(x, r, before)
                handle = graph.new_handle()
                rc = lib.launch_route(
                    torch.cuda.current_stream().cuda_stream,
                    *[z.data_ptr() for z in (scores, slots, plan.depths, plan.rows, plan.counts)],
                    self.rounded_threshold,
                    i,
                    handle,
                    b,
                )
                if rc:
                    raise RuntimeError(f"Routing failed with {rc}")
                dest = torch.empty_like(x)

                def high():
                    y, res = body.layers[i](positions, x, r)
                    dest.copy_(y)
                    r.copy_(res)

                def dispatch():
                    _, res = self.mixed[i](positions, x, r, plan, out=dest)
                    r.copy_(res)

                def pure():
                    _, res = self.mixed[i](positions, x, r, plan, tail=True, out=dest)
                    r.copy_(res)

                def small():
                    if self.policy == "streams":
                        # BF16 queue is almost full. Mask writes for inactive slots
                        # and process the short INT4 queue on a different stream.
                        layer = body.layers[i]
                        ids4 = plan.rows[b : b + 16]
                        mapped, idx, pos, h, residual = _select(ids4, slots, positions, x, r)
                        other = self.pair.other
                        root = torch.cuda.current_stream()
                        other.wait_stream(root)
                        name = layer.self_attn.attn.layer_name
                        with torch.cuda.stream(other), _context(name, mapped, idx):
                            y, residual = self.mixed[i](pos, h, residual, tail=True)
                        with _context(name, torch.where(plan.depths == 16, slots, -1)):
                            high()
                        root.wait_stream(other)
                        _publish(ids4, y, residual, dest, r)
                    else:
                        plan.small = True
                        dispatch()
                        plan.small = False

                def late():
                    plan.late = True
                    dispatch()
                    plan.late = False

                graph.capture_switch(handle, high, dispatch, pure, small, late)

                def resume():
                    step(i + 1, dest, r, after)

                def drain():
                    hidden, res = dest, r
                    for layer in self.mixed[i + 1 :]:
                        hidden, res = layer(positions, hidden, res, tail=True)
                    finish(hidden, res)

                # These are polling points, never forced precision transitions.
                if i in (2, 3, 5, 8, 11):
                    done = graph.new_handle()
                    graph.set_handle(done, plan.counts[0] == 0)
                    graph.capture_if_else(done, drain, resume)
                else:
                    resume()

            try:
                x = body.embed_input_ids(ids)
                before = normalize_for_cosine(x, self.epsilon)
                h, r = body.layers[0](positions, x, None)
                step(1, h, r, before)
            finally:
                graph.close()
