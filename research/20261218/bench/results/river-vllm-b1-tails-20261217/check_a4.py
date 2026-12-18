"""Compare explicit RN FP32 arithmetic on CPU to the original CUDA reference."""
from test_tails import *
from unittest.mock import patch
import numpy as np
from tails import fake_a4 as original

def diagnose(x,g):
    y=original(x,g)
    v=x.float().view(-1,g)
    lo=v.amin(-1,keepdim=True).clamp(max=0)
    hi=v.amax(-1,keepdim=True).clamp(min=0)
    approx=((hi-lo)/15).clamp(min=1e-12)
    a=v.cpu().numpy()
    lo=lo.cpu().numpy()
    hi=hi.cpu().numpy()
    exact=np.maximum(np.divide(hi-lo,np.float32(15)),np.float32(1.e-12))
    zp=np.floor(-lo/exact+np.float32(.5))
    codes=np.clip(np.floor(a/exact+np.float32(.5))+zp,0,15)
    expected=torch.tensor((codes-zp)*exact).bfloat16().view_as(y)
    torch.testing.assert_close(y.cpu(),expected,rtol=0,atol=0)
    other=approx.cpu().numpy()
    pos=np.argwhere(np.floor(a/exact+.5)!=np.floor(a/other+.5))
    for i,j in pos[:3]:
        print('v',a[i,j],'RN',exact[i,0],'GPU /15',other[i,0],'ratios',a[i,j]/exact[i,0],a[i,j]/other[i,0])
    print('checked',g,x.numel(),'FP32 RN mismatches 0','GPU scale differences',np.sum(exact!=other))
    return y

if __name__=='__main__':
    torch.manual_seed(112)
    for g in (32,128):
        for width in (2048,8192):
            x=torch.randn((1,width),device='cuda',dtype=torch.bfloat16)
            x[:,0:g]=0
            x[:,g:2*g]=1
            x[:,2*g:3*g]=-3
            x[:,3*g]=2000
            diagnose(x,g)
