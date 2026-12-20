"""Single-GPU greedy decode must preserve BF16 rounding and stable ties."""

import unittest
from unittest.mock import Mock

import torch


class GreedyTests(unittest.TestCase):
    def test_non_river_model_keeps_its_own_logits_processor(self):
        from river_vllm.greedy import greedy_ids

        model = Mock()
        x = torch.ones(64, 2048)
        model.compute_logits.return_value = torch.tensor([[1., 3., 2.]]).expand(64, 3)
        self.assertEqual(greedy_ids(model, x).tolist(), [1] * 64)
        model.compute_logits.assert_called_once_with(x)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_project_argmax_matches_bf16_logits(self):
        from river_vllm.greedy import project_argmax

        rng = torch.Generator(device="cuda").manual_seed(1221)
        opts = dict(device="cuda", generator=rng, dtype=torch.bfloat16)
        weight = torch.randn(128256, 2048, **opts)
        for b in (64, 128):
            x = torch.randn(b, 2048, **opts)
            self.assertTrue(torch.equal(project_argmax(x, weight), (x @ weight.T).argmax(-1)))

        # A larger FP32 dot in the last tile ties after BF16 rounding.
        weight.zero_()
        weight[63, 0] = 1.
        weight[64, 0] = 1.
        weight[-1, :2] = 1.
        x = torch.zeros(128, 2048, dtype=weight.dtype, device=weight.device)
        x[:, 0] = 1.
        x[0, 1] = 1. / 1024
        x[1, 1] = 1.
        x[2].zero_()
        x[3, 1] = float("nan")
        weight[71, 2] = float("inf")
        weight[129, 2] = float("inf")
        x[:, 2] = -1.
        x[4, 2] = 0.
        x[5, 2] = 1.
        ref = (x @ weight.T).argmax(-1)
        self.assertEqual(ref[:6].tolist(), [63, 128255, 0, 0, 71, 71])
        self.assertTrue(torch.equal(project_argmax(x, weight), ref))
