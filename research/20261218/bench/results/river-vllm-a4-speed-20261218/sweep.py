"""Homogeneous and mixed projections with full input packing and output scatter."""
import json,sys
import torch
from micro import setup, measure, SHAPES, OUT
from native4 import Project
from check import plan
from river_vllm.hetero import extension, configuration

def main(lib):
    torch.manual_seed(782)
    configs=[(w,n) for w in (2,4,8) for n in (1,2,4) if (w,n)!=(8,4)]
    results=[]
    for k,n in SHAPES:
        x,w,q,s,high,marlin,truth=setup(k,n,128)
        proj=Project(w,q,s,lib)
        for b in [1,64,128]:
            for h in ([0] if b==1 else [0,4,b//2,b-4]):
                a=x[:b]
                p,ids=plan(b,h)
                def func(cfg):
                    return proj(a,p,config=cfg,tail=h==0)
                fns={'bf':lambda: high(a),'marlin':lambda:marlin(a)}
                if h:
                    fns['mixed']=lambda:extension().project(a,proj.high,oldlow, s,p.rows,p.counts,
                                                               *configuration(b,k,n),False,False,None)
                    oldlow=q.view(k//64,4,n//64,32,4).permute(2,4,0,3,1).contiguous()
                fns.update({f'w{u}n{v}':lambda cfg=(u,v):func(cfg) for u,v in configs})
                us=measure(fns,repeat=16)
                best=min((key for key in us if key.startswith('w')),key=us.get)
                row=dict(k=k,n=n,b=b,h=h,us=us,best=best)
                print(k,n,b,h,best,us[best],us['bf'],us.get('mixed',us['marlin']))
                results.append(row)
                (OUT/'result.json').write_text(json.dumps(results))
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()),torch.inference_mode():
        main(sys.argv[1])
