"""Replay both graph buckets with changing row membership and paged KV slots."""
from types import SimpleNamespace
import unittest

import torch
from vllm.forward_context import get_forward_context, override_forward_context

from river_vllm.row_decode import Plan
from river_vllm.runtime import build_llm
from river_vllm.streams import DualStream


class StreamTest(unittest.TestCase):
    def test_invalid_modes_and_capacities(self):
        for mode, size, policy in [('latched', 64, 'sparse'), ('hetero', 32, 'adaptive'),
                                   ('hetero', 64, 'unknown')]:
            with self.assertRaises(ValueError):
                build_llm('unused', decode_graph=mode, capture_sizes=(size,), stream_policy=policy)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA graph required')
    def test_queue_positions_residuals_and_disjoint_kv_writes(self):
        class Layer:
            self_attn = SimpleNamespace(attn=SimpleNamespace(layer_name='layer'))

            def run(self, pos, x, residual, delta):
                ctx = get_forward_context()
                meta = ctx.attn_metadata['layer']
                slots = ctx.slot_mapping['layer']
                self.assert_slot_owner(slots, meta)
                owner = torch.where(slots >= 0, slots, b)
                writes.scatter_add_(0, owner, torch.ones_like(slots))
                stamp = meta.block_table[:, 0] + meta.seq_lens + pos
                residual.add_(delta)
                return x + stamp[:, None] + delta, residual

            @staticmethod
            def assert_slot_owner(slots, meta):
                assert slots.data_ptr() == meta.slot_mapping.data_ptr()

            def __call__(self, *args):
                return self.run(*args, 1)

            def _forward_quant(self, *args):
                return self.run(*args, 2)

        with torch.cuda.stream(torch.cuda.Stream()):
            for b in (64, 128):
                p = torch.arange(b, device='cuda')
                slots = (p * 3) % b
                slots[3] = -1
                plan = Plan(slots)
                meta = SimpleNamespace(block_table=(p * 5)[:, None], seq_lens=p+10, slot_mapping=slots)
                ctx = SimpleNamespace(attn_metadata={'layer': meta}, slot_mapping={'layer': slots})
                writes = p.new_zeros(b+1)
                x = torch.arange(b, device='cuda', dtype=torch.float32)[:, None].expand(-1, 2048).contiguous()
                r, y = torch.empty_like(x), torch.empty_like(x)
                q = DualStream(x.device)
                q.prepare(torch.cuda.current_stream())
                for balanced in (False, True):
                    with override_forward_context(ctx):
                        def run():
                            writes.zero_()
                            r.copy_(x)
                            q.run(Layer(), p, x, r, plan, y, balanced=balanced)

                        def route(h):
                            score = torch.ones_like(p, dtype=torch.bfloat16)
                            valid = p[slots >= 0]
                            score[valid[torch.randperm(len(valid), device=p.device)[:h]]] = 0
                            plan.update(score, .5, 1)
                            return score

                        route(b//2 if balanced else b-2)
                        run()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            run()
                        for h in ([b//2, b//2-15, b//2-5] if balanced else [b-2, b-8, b-3]):
                            score = route(h)
                            graph.replay()
                            live = slots >= 0
                            inc = (score.float()+1)[:, None]
                            torch.testing.assert_close(y[live], (x + (7*p+10)[:, None] + inc)[live])
                            torch.testing.assert_close(r[live], (x + inc)[live])
                            self.assertEqual(writes[:-1].sum().item(), b-1)
                            self.assertTrue((writes[slots[live]] == 1).all())
                            self.assertIs(get_forward_context(), ctx)
                            self.assertIs(meta.slot_mapping, slots)
