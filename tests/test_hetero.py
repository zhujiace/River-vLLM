"""Reference checks for the experimental route-A graph."""
import unittest
from unittest.mock import patch

import torch

from river_vllm.eager import EagerDispatch
from river_vllm.hetero import configuration, extension, pack_compact_bf16, pack_weights
from river_vllm.row_decode import Plan


class FallbackTest(unittest.TestCase):
    def test_compact_capture_sizes_and_mode(self):
        from river_vllm.runtime import build_llm
        for sizes, mode in [((64,), 'latched'), ((32, 64), 'hetero'), ((96,), 'hetero')]:
            with self.assertRaisesRegex(ValueError, 'Compact BF16'):
                build_llm('unused', capture_sizes=sizes, decode_graph=mode, compact_bf16=True)

    def test_compact_special_values_use_raw_plane(self):
        # Include -0, a subnormal, infinity and a NaN with a payload.
        bits = torch.full((64, 128), 109 << 7, dtype=torch.int16)
        bits[5, :4] = torch.tensor([-32768, 1, 0x7f80, 0x7fc3], dtype=torch.int16)
        bits[-1, -1] = 125 << 7
        full, _ = pack_weights(bits.view(torch.bfloat16), torch.zeros(8, 128, dtype=torch.int))
        packed = pack_compact_bf16(full)
        self.assertEqual(packed[:8].tolist(), [1, 0, 0, 0, 0, 0, 0, 2])
        self.assertEqual(packed.numel(), 8 * 385 + 2 * 128)
        first = packed[8:8+384].view(3, 32, 4)
        raw = torch.cat([first, packed[-256:-128].view(1, 32, 4)])
        expected = full[:, 0].contiguous().view(torch.int32).view(4, 32, 4)
        self.assertTrue(torch.equal(raw, expected.permute(2, 1, 0)))

    def test_prefill_mlp_writes_directly_only_for_plain_inference(self):
        from river_vllm import model

        class Down:
            quant_method = object()
            weight = torch.tensor([[1., 2.], [3., -1.]])
            bias = None

        class MLP:
            down_proj = Down()
            act_fn = staticmethod(torch.relu)

            def __init__(self):
                self.direct_sizes = []

            def gate_up_proj(self, tile):
                self.direct_sizes.append(len(tile))
                return tile + 1, None

            def __call__(self, x):
                return torch.relu(x + 1) @ Down.weight.t()

        mlp = MLP()
        x = (torch.arange(65537 * 2).reshape(-1, 2) % 17).float() - 8
        expected = mlp(x)
        with (patch.object(model, "RowParallelLinear", Down),
              patch.object(model, "UnquantizedLinearMethod", object),
              patch.object(model.envs, "VLLM_BATCH_INVARIANT", False)):
            fallback = x.clone()
            model._prefill_mlp(mlp, fallback)
            self.assertEqual(mlp.direct_sizes, [])
            torch.testing.assert_close(fallback, expected)
            with torch.inference_mode():
                model._prefill_mlp(mlp, x)
            self.assertEqual(mlp.direct_sizes, [32768, 32768, 1])
            torch.testing.assert_close(x, expected)

    def test_prefill_rows_stay_high_and_decode_rows_latch_individually(self):
        class Layer:
            def __init__(self, values):
                self.state = torch.tensor(values, dtype=torch.bfloat16)

            def __call__(self, positions, hidden, residual):
                return self.state, torch.zeros_like(self.state)

        class Body:
            layers = [Layer([[1, 0], [1, 0], [0, 1]]),
                      Layer([[1, 0], [0, 1], [0, 1]]),
                      Layer([[1, 0], [1, 0], [1, 0]])]
            end_layer = 3
            options = {"threshold": .7}
            forward = None
            norm = staticmethod(lambda h, r: (h + r, r))

        observed = []

        def mix(layer, positions, hidden, residual, groups):
            observed.append(tuple(ix.tolist() for ix in groups))
            return layer(positions, hidden, residual)

        dispatch = EagerDispatch(Body(), decode_graph="hetero")
        indices = (torch.tensor([0]), torch.tensor([1, 2]))
        with patch('river_vllm.eager.mixed_layer', side_effect=mix):
            _, depths = dispatch.forward(torch.arange(3), torch.tensor([[1, 0]]*3).bfloat16(), indices)
        self.assertEqual(observed, [([0, 2], [1]), ([0], [1, 2])])
        self.assertEqual(depths.tolist(), [3, 1, 2])


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8,
                     "BF16 tensor cores required")
class HeteroTest(unittest.TestCase):
    def test_compact_packets_match_bf16_for_all_splits(self):
        gen = torch.Generator(device='cuda').manual_seed(109)
        kw = dict(device='cuda', generator=gen)
        n, k = 1024, 256
        # Cover all 4096 in-range sign/exponent/mantissa combinations.
        bits = torch.arange(n * k, device='cuda').view(n, k)
        bits = ((bits & 2047) + (109 << 7)) | ((bits & 2048) << 4)
        bits[::128, ::32] = 108 << 7
        w = bits.to(torch.int16).view(torch.bfloat16)
        q = torch.randint(-2**31, 2**31, (k//16, n*2), dtype=torch.int, **kw)
        high, low = pack_weights(w, q)
        compact = pack_compact_bf16(high)
        scales = torch.full((k//128, n), .125, device='cuda', dtype=w.dtype)
        for b in (64, 128):
            cfg = configuration(b, 2048, 16384)
            plan = Plan(torch.arange(b, device='cuda'))
            x = torch.randn((b, k), **kw).bfloat16()
            for h in range(b + 1):
                plan.update((torch.randperm(b, **kw) >= h).bfloat16(), .5, 1)
                args = (low, scales, plan.rows, plan.counts, *cfg, False)
                ref = extension().project(x, high, *args)
                out = extension().project(x, compact, *args)
                self.assertTrue(torch.equal(ref.view(torch.int16), out.view(torch.int16)), (b, h))
            with self.assertRaisesRegex(RuntimeError, 'buffer length'):
                extension().project(x, compact[:-1], *args)

    def test_alignment_mask_strict_threshold_and_replay_reset(self):
        for m in (1, 7, 16, 17, 32, 49, 64, 65, 96, 127, 128):
            slots = torch.arange(m, device='cuda')
            scores = torch.zeros(m, dtype=torch.bfloat16, device='cuda')
            plan = Plan(slots)
            plan.update(scores, .5, 1)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                plan.update(scores, .5, 1)
                plan.update(torch.zeros_like(scores), .5, 2)
            for h in (0, 1, m//2, m):
                scores.fill_(1.)
                permutation = torch.randperm(m, device='cuda')
                scores[permutation[:h]] = .5
                slots.copy_(torch.arange(m, device='cuda'))
                if m > 1:
                    slots[1] = -1
                graph.replay()
                valid = slots >= 0
                high = (scores <= .5) & valid
                expected = torch.where(valid, torch.where(high, 16, 1), 0)
                self.assertEqual(plan.depths.tolist(), expected.tolist())
                hi = high.nonzero().flatten().tolist()
                lo = (~high).nonzero().flatten().tolist()
                self.assertEqual(plan.counts.tolist(), [len(hi), len(lo)])
                result = hi + [-1] * (-len(hi) % 16) + lo
                self.assertEqual(plan.rows.tolist(), result + [-1]*(len(plan.rows)-len(result)))
                self.assertEqual(plan.flags.tolist(), [not hi, len(hi) == valid.sum().item()])

    def test_mma_matches_independently_unpacked_weights(self):
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_permute_scales

        generator = torch.Generator(device='cuda').manual_seed(217)
        kwargs = dict(device='cuda', generator=generator)
        k, n = 256, 1024
        w = torch.randint(-7, 8, (n, k), **kwargs).bfloat16()
        raw = torch.randint(-2**31, 2**31, (k//8, n), dtype=torch.int, **kwargs)
        q = ops.gptq_marlin_repack(raw, size_k=k, size_n=n, num_bits=4, is_a_8bit=False)
        scales = torch.randint(1, 5, (k//128, n), **kwargs).bfloat16() / 8
        s = marlin_permute_scales(scales, k, n, 128)
        dense = torch.stack([(raw >> (4*j)) & 15 for j in range(8)], 1).reshape(k, n)
        dense = (dense.float()-8)*scales.repeat_interleave(128, dim=0)
        full, quant = pack_weights(w, q)
        for b in (7, 32, 64, 96, 128):
            x = torch.randint(-2, 3, (b, k), **kwargs).bfloat16()
            plan = Plan(torch.arange(b, device='cuda'))
            options = {configuration(b, dim, out) for dim, out in (
                (2048, 3072), (2048, 2048), (2048, 16384), (8192, 2048))}
            for h in sorted({0, 1, b//2, b-1, b}):
                upper = torch.randperm(b, **kwargs) < h
                plan.update((~upper).bfloat16(), .5, 1)
                ref = torch.where(upper[:, None], x.float() @ w.float().T, x.float() @ dense).bfloat16()
                for opt in options:
                    out = extension().project(x, full, quant, s, plan.rows, plan.counts, *opt, False)
                    torch.testing.assert_close(out, ref, rtol=0, atol=0)
                if b == 64 and not h:
                    for opt in [(1, 4, 1), (1, 8, 2)]:
                        out = extension().project(x, full, quant, s, plan.rows, plan.counts, *opt, True)
                        torch.testing.assert_close(out, ref, rtol=0, atol=0)

    def test_fused_down_keeps_silu_rounding_and_scatter_order(self):
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_permute_scales

        gen = torch.Generator(device='cuda').manual_seed(77)
        kw = dict(device='cuda', generator=gen)
        k, n = 256, 1024
        w = torch.randn(n, k, **kw).bfloat16()
        raw = torch.randint(-2**31, 2**31, (k//8, n), dtype=torch.int, **kw)
        q = ops.gptq_marlin_repack(raw, size_k=k, size_n=n, num_bits=4, is_a_8bit=False)
        full, quant = pack_weights(w, q)
        s = marlin_permute_scales(torch.rand(k//128, n, **kw).bfloat16(), k, n, 128)
        for b in (7, 32, 64, 65, 128):
            plan = Plan(torch.arange(b, device='cuda'))
            plan.update((torch.randperm(b, **kw) >= b//3).bfloat16(), .5, 1)
            gate = torch.randn(b, 2*k, **kw).bfloat16()
            act = gate.new_empty((b, k))
            torch.ops._C.silu_and_mul(act, gate)
            args = (full, quant, s, plan.rows, plan.counts, *configuration(b, 8192, 2048), False)
            expected = extension().project(act, *args)
            actual = extension().project(gate, *args, True)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            target = torch.full_like(actual, float("nan"))
            result = extension().project(gate, *args, True, target)
            self.assertEqual(result.data_ptr(), target.data_ptr())
            torch.testing.assert_close(target, expected, rtol=0, atol=0)
            with self.assertRaises(RuntimeError):
                extension().project(gate, *args, True, target.float())
            with self.assertRaises(RuntimeError):
                extension().project(gate, *args, True, full.view(-1)[:b*n].view(b,n))

    def test_shared_prefix_preserves_bits_across_private_suffixes_and_padding(self):
        from types import SimpleNamespace
        from river_vllm.paged_gqa import paged_decode

        gen = torch.Generator(device='cuda').manual_seed(891)
        kw = dict(device='cuda', generator=gen)
        b = 128
        q = torch.randn(b, 48, 64, **kw).bfloat16()[:, :32]
        cache = torch.randn(40 + 4*b, 16, 8, 128, **kw).bfloat16().transpose(1, 2)
        table = torch.arange(40, device='cuda', dtype=torch.int32).flip(0).repeat(b, 1)
        table[:, 36:] = torch.arange(40, 40 + 4*b, device='cuda').reshape(b, 4)
        lens = torch.randint(577, 641, (b,), dtype=torch.int32, **kw)
        slots = torch.arange(b, device='cuda')
        slots[::7] = -1
        meta = SimpleNamespace(block_table=table, seq_lens=lens, slot_mapping=slots, max_query_len=1)
        ref = torch.full_like(q, -17, memory_format=torch.contiguous_format)
        paged_decode(None, q, None, None, cache, meta, ref)
        scratch = torch.empty((b * 8, 264), device='cuda')
        for pages in (32, 34, 36):
            out = torch.full_like(ref, -17)
            paged_decode(None, q, None, None, cache, meta, out,
                         prefix=table[0, :pages], scratch=scratch)
            self.assertTrue(torch.equal(ref.view(torch.int16), out.view(torch.int16)))
        with self.assertRaises(ValueError):
            paged_decode(None, q, None, None, cache, meta, ref,
                         prefix=table[0, :35], scratch=scratch)

    def test_paged_decode_respects_noncontiguous_pages_lengths_and_padding(self):
        from types import SimpleNamespace
        from river_vllm.paged_gqa import paged_decode

        gen = torch.Generator(device='cuda').manual_seed(513)
        kw = dict(device='cuda', generator=gen)
        b = 128
        q = torch.randn(b, 48, 64, **kw).bfloat16()[:, :32, :]
        # Same logical shape and physical order as the vLLM LBNHC cache.
        cache = torch.randn(8*b, 16, 8, 128, **kw).bfloat16().transpose(1, 2)
        table = torch.randperm(8*b, **kw).int().view(b, 8)
        lengths = torch.tensor([1, 15, 16, 17, 31, 32, 65, 127] * 16,
                               dtype=torch.int32, device='cuda')
        slots = torch.arange(b, device='cuda')
        slots[5] = -1
        meta = SimpleNamespace(block_table=table, seq_lens=lengths, slot_mapping=slots, max_query_len=1)
        out = torch.zeros_like(q, memory_format=torch.contiguous_format)
        paged_decode(None, q, None, None, cache, meta, out)
        self.assertEqual(out[5].count_nonzero().item(), 0)
        k, v = cache[table].transpose(1, 2).reshape(b, 8, 128, 128).float().chunk(2, -1)
        logits = q.reshape(b, 8, 4, 64).float() @ k.transpose(-1, -2) / 8
        mask = torch.arange(128, device='cuda') >= lengths[:, None]
        logits.masked_fill_(mask[:, None, None, :], -torch.inf)
        ref = (logits.softmax(-1) @ v).reshape(b, 32, 64)
        ref[5].zero_()
        self.assertLess(((ref-out.float()).norm()/ref.norm()).item(), .005)
