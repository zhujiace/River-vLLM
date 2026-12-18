"""Profile projection kernels separately at row splits near the layer 8 and 16 means."""
from pathlib import Path
import json
import torch
from check import plan
from micro import OUT, SHAPES, setup
from native4 import Project,load

def run():
    torch.manual_seed(903)
    cfg=json.loads(Path(__file__).with_name('config.json').read_text())
    selected=json.loads(Path(__file__).with_name('chosen.json').read_text())
    cases=[]
    for k,n in SHAPES[2:]:
        x,w,q,s,linear,*_=setup(k,n,128)
        op=Project(w,q,s)
        for b in [64,128]:
            for h in [b,round(.91*b),round(.045*b)]:
                p,_=plan(b,h)
                def call():
                    if h==b:
                        return linear(x[:b])
                    choice=selected[f'{b}-{k}-{n}']
                    warps,width=cfg[f'{b}-{k}-{n}']['mixed']
                    op.fn=load(choice['lib'])
                    return op(x[:b],p,config=(warps,choice['code'] or width))
                for _ in range(5):
                    call()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                out=call()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
                cases.append(dict(b=b,k=k,n=n,h=h))
                print(cases[-1])
    (OUT/'result.json').write_text(json.dumps(cases))

if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
        run()
