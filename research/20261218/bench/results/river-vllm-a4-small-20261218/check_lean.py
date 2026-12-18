"""Compare both kernels bit for bit for every split at each supported projection."""
import torch
import json
from pathlib import Path
from micro import setup, SHAPES, OUT
from check import plan
from native4 import Project,load
from lean_ops import SmallProject

def main():
    root=Path(__file__).parent
    selections=json.loads((root/'chosen.json').read_text())
    cfg=json.loads((root/'config.json').read_text())
    torch.manual_seed(1271)
    rows=[]
    for k,n in SHAPES:
        x,w,q,s,*_=setup(k,n,128)
        if k==8192:x=torch.cat([x,torch.randn_like(x)],1)
        proj=Project(w,q,s)
        for b in [64,128]:
            key=f'{b}-{k}-{n}'
            c=selections[key]
            alt=SmallProject(w,q,s)
            alt.key=key
            alt.prepare()
            warps,width=cfg[key]['mixed']
            for h in range(b+1):
                p,_=plan(b,h)
                def call(lib,code):
                    proj.fn=load(lib)
                    return proj(x[:b],p,config=(warps,code),gated=k==8192)
                ref=call('a4',width)
                p.late=0<h<16
                p.small=0<b-h<16
                result=alt(x[:b],p,config=(warps,width),gated=k==8192)
                assert torch.equal(result,ref),(key,c,h)
            tail=cfg[key]['tail']
            proj.fn=load('a4')
            assert torch.equal(proj(x[:b,:k].contiguous(),tail=True,config=tail),alt(x[:b,:k].contiguous(),tail=True,config=tail))
            print(key,'verified',b+1)
            rows.append([key,b+1])
    (OUT/'result.json').write_text(json.dumps(rows))

if __name__=='__main__':
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        main()
