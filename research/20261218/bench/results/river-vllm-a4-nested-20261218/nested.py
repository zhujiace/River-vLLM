"""Original signed GPTQ nibble and an offline fitted residual for BF16 MMA."""
import torch

def base(op):
    n,k=op.n,op.k
    packed=op.low.view(n//16,k//32,8,4,2,1)
    q=((packed >> (4*torch.arange(8,device='cuda',dtype=torch.int32)))&15)^8
    return (q.permute(0,4,2,1,3,5).reshape(n,k//128,128)-8).to(torch.int8)

def encode(w,q,scales,bits,fit=False):
    # Never change the GPTQ base or its scales used by the low path.
    limit=1<<(bits-1)
    x=w.float().reshape_as(q)
    code=q.float()
    gain=scales.t().contiguous().unsqueeze(-1)
    if fit:
        gain=((x*code).sum(-1,True)/code.square().sum(-1,True).clamp_min(1)).bfloat16()
    e=x-code*gain
    t=torch.maximum(e.amax(-1,True)/(limit-1),-e.amin(-1,True)/limit).clamp_min_(1e-12).bfloat16()
    r=(e/t).round_().clamp_(-limit,limit-1).to(torch.int8)
    return gain,t,r

def rebuild(q,gain,t,r):
    # Product of the correction is rounded before the base FMA.
    return (q.float()*gain+(r.float()*t).bfloat16()).bfloat16().flatten(1)
