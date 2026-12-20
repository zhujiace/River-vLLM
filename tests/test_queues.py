"""Regression checks for dynamically partitioned BF16 and W4A4 projections."""
from types import SimpleNamespace
import unittest

import torch

from river_vllm.runtime import build_llm


class QueueTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fused_norm_preserves_native_residual_and_int4_projection(self):
        from vllm import _custom_ops as ops
        from river_vllm.queue_decode import Projection

        rng = torch.Generator(device="cuda").manual_seed(1220)
        args = dict(device="cuda", generator=rng)
        k = 2048
        norm = SimpleNamespace(weight=torch.randn(k, **args).bfloat16(), variance_epsilon=1e-5)
        for n in (3072, 16384):
            high = SimpleNamespace(weight=torch.empty((n, k), dtype=torch.bfloat16, device="meta"))
            low = SimpleNamespace(
                qweight=torch.randint(-2**31, 2**31, (k // 16, n * 2), dtype=torch.int32, **args),
                scales=(torch.rand(k // 128, n, **args) * .02).bfloat16(),
            )
            proj = Projection(high, low, tail_only=True)
            for b in (16, 32, 48, 64, 96, 128, 192, 256, 512):
                x, r = torch.randn(2, b, k, **args).bfloat16()
                r[0] = -x[0]
                x[1].zero_()
                r[1].mul_(1e-12)
                h, res = x.clone(), r.clone()
                ops.fused_add_rms_norm(h, res, norm.weight, norm.variance_epsilon)
                expected = proj(h, None, True)
                actual = proj(x, None, True, normalize=(r, norm))
                self.assertTrue(torch.equal(res.view(torch.int16), r.view(torch.int16)))
                self.assertTrue(torch.equal(expected.view(torch.int16), actual.view(torch.int16)))
            with self.assertRaises(ValueError):
                proj(x, None, True, normalize=(r[:, :1024], norm))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_tuned_tail_matches_other_tiles_with_the_same_k_stripes(self):
        from river_vllm.queue_decode import prepare

        lib = prepare()[1]
        rng = torch.Generator(device="cuda").manual_seed(1221)
        opts = dict(device="cuda", generator=rng)
        stream = torch.cuda.current_stream().cuda_stream
        for b, k, n, warps, code, reference in (
            (64, 2048, 16384, 2, 12, 14),
            (128, 2048, 16384, 2, 22, 14),
            (128, 2048, 2048, 4, 24, 22),
            (128, 8192, 2048, 4, 24, 22),
        ):
            gated = k == 8192
            x = torch.randn(b, k * (1 + gated), dtype=torch.bfloat16, **opts)
            q = torch.randint(-2**31, 2**31, (n * k // 8,), dtype=torch.int32, **opts)
            scales = (torch.rand(n * k // 128, **opts) * .02).bfloat16()
            low = x.new_empty((b, k // 2))
            act = x.new_empty((b, k // 32), dtype=torch.float32)
            outputs = []
            for tile in (reference, code):
                y = x.new_empty((b, n))
                tensors = [x, None, q, scales, None, None, None, low, act, y]
                status = lib.queue_tail(
                    stream, *[v.data_ptr() if v is not None else None for v in tensors],
                    b, k, n, 1, gated, warps, tile,
                )
                self.assertEqual(status, 0)
                outputs.append(y.view(torch.int16))
            self.assertTrue(torch.equal(*outputs))

    def test_reject_incompatible_configurations_before_loading(self):
        valid = dict(decode_graph="hetero", capture_sizes=(64,), queue_policy="tiles")
        for update in (dict(queue_policy="unknown"), dict(capture_sizes=(32,)),
                       dict(capture_sizes=(64, 128)), dict(stream_policy="adaptive"),
                       dict(compact_bf16=True), dict(decode_graph="latched")):
            with self.subTest(update=update), self.assertRaises(ValueError):
                build_llm("unused", **(valid | update))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_packed_and_interleaved_rows_match_independent_int4_reference(self):
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_permute_scales
        from river_vllm.row_decode import Plan
        from river_vllm.queue_decode import Projection

        k, n = 2048, 3072
        rng = torch.Generator(device="cuda").manual_seed(72)
        args = dict(device="cuda", generator=rng)
        w = torch.randint(-3, 4, (n, k), **args).bfloat16()
        raw = torch.randint(-2**31, 2**31, (k//8, n), dtype=torch.int, **args)
        q = ops.gptq_marlin_repack(raw, size_k=k, size_n=n, num_bits=4, is_a_8bit=False)
        scales = torch.randint(1, 5, (k//128, n), **args).bfloat16() / 8
        dense = torch.stack([(raw >> (4*j)) & 15 for j in range(8)], 1).reshape(k, n)
        dense = (dense.float() - 8) * scales.repeat_interleave(128, dim=0)
        low = SimpleNamespace(qweight=q, scales=marlin_permute_scales(scales, k, n, 128))
        op = Projection(SimpleNamespace(weight=w), low)
        tail = Projection(SimpleNamespace(weight=w), low, tail_only=True)
        self.assertIsNone(tail.high)
        for b in (16, 32, 48, 64, 96, 128, 192, 256, 512):
            # Exact affine grid including both endpoints, zero and signed overflow.
            x = torch.randint(0, 16, (b, k), **args).bfloat16()
            x[:, ::32], x[:, 1::32] = 0., 15.
            x -= (torch.arange(b, device="cuda") % 16)[:, None].bfloat16()
            a, z = x.float() @ w.float().T, x.float() @ dense
            torch.testing.assert_close(op(x, None, True), z.bfloat16(), rtol=0, atol=0)
            torch.testing.assert_close(tail(x, None, True), z.bfloat16(), rtol=0, atol=0)
            if b not in (64, 128):
                continue  # Auxiliary shapes only support homogeneous W4A4.
            plan = Plan(torch.arange(b, device="cuda"))
            with self.assertRaisesRegex(ValueError, "tail-only"):
                tail(x, plan, False)
            for high in (1, 8, 15, 16, b//2, b-16, b-9, b-8, b-1):
                mask = torch.randperm(b, **args) < high
                plan.update((~mask).bfloat16(), .5, 1)
                plan.small, plan.late = b-high < 16, high < 16
                ref = torch.where(mask[:, None], a, z).bfloat16()
                torch.testing.assert_close(op(x, plan, False), ref, rtol=0, atol=0)
