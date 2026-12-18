"""Independent tensor checks for both B1 tail interventions."""
from types import SimpleNamespace
import json
import unittest
from pathlib import Path
import torch
from torch.nn import functional as F
from tails import fake_a4, narrow, select

class TailTests(unittest.TestCase):
    def test_calibration_nested(self):
        cal = json.loads((Path(__file__).resolve().parent/'cal01/scores.json').read_text())
        self.assertEqual(len(cal['sizes']), 200)
        scores = torch.tensor(cal['scores'])
        self.assertEqual(scores.shape, (15,8192))
        for row in scores:
            small = set(select(row,4096).tolist())
            large = set(select(row,6144).tolist())
            self.assertTrue(small < large < set(select(row,7168).tolist()))
            self.assertEqual(len(small),4096)
            self.assertEqual(len(large),6144)

    def test_down_columns_and_gate_up_rows(self):
        torch.manual_seed(34)
        x = torch.randn(1,16)
        gate, up, down = torch.randn(32,16), torch.randn(32,16), torch.randn(16,32)
        def act(v):
            g,u = v.chunk(2,-1)
            return F.silu(g)*u
        mlp = SimpleNamespace(gate_up_proj=SimpleNamespace(weight=torch.cat([gate,up])),
                              down_proj=SimpleNamespace(weight=down),act_fn=act)
        ref = F.silu(x@gate.T)*(x@up.T)
        for width in [16,24,32]:
            idx = select(torch.rand(32), width)
            masked = torch.zeros_like(ref)
            masked[:,idx] = ref[:,idx]
            torch.testing.assert_close(narrow(mlp,idx)(x),masked@down.T)
        self.assertEqual(select(torch.ones(8),3).tolist(),[0,1,2])
        with self.assertRaises(ValueError):
            select(torch.ones(2),3)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires Triton on GPU')
    def test_a4_zero_ranges_outliers_and_group_bounds(self):
        torch.manual_seed(112)
        for group in (32,128):
            for width in (2048,8192):
                x = torch.randn((1,width),device='cuda',dtype=torch.bfloat16)
                x[:,0:group]=0
                x[:,group:2*group]=1
                x[:,2*group:3*group]=-3
                x[:,3*group]=2000
                frozen=x.clone()
                y=fake_a4(x,group)
                self.assertTrue(torch.equal(x,frozen))
                # Independent CPU FP32 division. GPU scalar division may multiply by reciprocal.
                v=x.float().cpu().view(-1,group)
                hi=v.amax(-1,keepdim=True).clamp(min=0)
                lo=v.amin(-1,keepdim=True).clamp(max=0)
                scale=((hi-lo)/torch.full_like(hi,15.0)).clamp(min=1e-12)
                z=(-lo/scale+.5).floor()
                q=((v/scale+.5).floor()+z).clamp(0,15)
                expected=((q-z)*scale).bfloat16().view_as(y)
                torch.testing.assert_close(y.cpu(),expected,rtol=0,atol=0)
                self.assertTrue(torch.isfinite(y).all())
                self.assertLessEqual(max(row.unique().numel() for row in y.view(-1,group)),16)

if __name__=='__main__':
    unittest.main(verbosity=2)
