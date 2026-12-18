"""Audit packed Marlin bits, G32 affine arithmetic, split rows and fused SwiGLU."""
import json,sys,os
from pathlib import Path
import torch
from types import SimpleNamespace
from micro import setup,measure,SHAPES,OUT
from native4 import Project
from tails import fake_a4

def plan(b,h):
    indices=torch.randperm(b,device='cuda',dtype=torch.int32)
    rows=indices.new_full(((b+15)//16*16+32,),-1)
    rows[:h]=indices[:h]
    start=(h+15)//16*16
    rows[start:start+b-h]=indices[h:]
    return SimpleNamespace(rows=rows,counts=rows.new_tensor([h,b-h])),indices.long()


def reference(x,project,weight,scale):
    n,k=project.n,project.k
    a=x.float().reshape(-1,k//32,32)
    lo=a.amin(-1,keepdim=True).clamp(max=0)
    hi=a.amax(-1,keepdim=True).clamp(min=0)
    s=((hi-lo)/torch.full_like(lo,15.)).clamp(min=1e-12)
    z=(-lo/s+.5).floor()
    q=((a/s+.5).floor()+z).clamp(0,15)-z
    fq=(q*s).view(-1,k)
    assert torch.equal(fq.bfloat16(),fake_a4(x,32))
    raw=project.low.view(n//16,k//32,8,4,2,1)
    shifts=torch.arange(8,device=x.device,dtype=torch.int32)*4
    full=(((raw>>shifts)&15)^8)-8
    full=full.permute(0,4,2,1,3,5).reshape(n,k)
    w=(full.float().reshape(n,k//128,128)*scale.t().unsqueeze(-1)).view(n,k)
    assert torch.equal(w.t().bfloat16(),weight)
    return fq@w.t()

def validate():
    torch.manual_seed(107)
    torch.backends.cuda.matmul.allow_tf32=False
    results=[]
    for k,n in SHAPES:
        x,w,q,s,high,marlin,truth=setup(k,n,128)
        proj=Project(w,q,s)
        for b,h in [(1,0),(64,0),(64,63),(64,17),(128,1),(128,64),(128,127),(128,128)]:
            a=x[:b].clone()
            a[0,:32]=0
            a[0,32:64]=torch.arange(32,device='cuda')
            a[0,64:96]=-torch.arange(32,device='cuda')
            p,idx=plan(b,h)
            inp=a
            gated=k==8192 and h>0
            if gated:
                inp=torch.cat([a,torch.randn_like(a)],dim=1)
                a=torch.nn.functional.silu(a)*inp[:,k:]
            gold=reference(a,proj,truth(),proj.scale)
            gold[idx[:h]]=a[idx[:h]].float()@w.float().t()
            cfg=json.loads(Path(__file__).with_name('config.json').read_text())[f'{b}-{k}-{n}']
            y=proj(inp,p,tail=h==0,gated=gated,config=cfg['tail' if h==0 else 'mixed'])
            err=(y.float()-gold).norm()/gold.norm()
            print(k,n,b,h,'relative L2',err.item())
            assert err<.003
            results.append([k,n,b,h,err.item()])
        del proj
    (OUT/'checked.json').write_text(json.dumps(results))


if __name__=='__main__':
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        validate()
