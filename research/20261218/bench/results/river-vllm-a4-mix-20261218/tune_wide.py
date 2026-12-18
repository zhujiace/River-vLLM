"""Pair each trial with a bitwise check and keep the original K partition."""
import json
import sys
from pathlib import Path
import torch
from micro import setup, SHAPES, OUT, measure
from native4 import Project, load
from check import plan

root = Path(__file__).resolve().parent
cfg = json.loads((root/'config.json').read_text())
def test(lib):
    torch.manual_seed(903)
    data = []
    for k,n in SHAPES:
        x,w,q,s,*_ = setup(k,n,128)
        if k==8192:
            x = torch.cat([x,torch.randn_like(x)],1)
        op=Project(w,q,s)
        for b in [64,128]:
            warps,width=cfg[f'{b}-{k}-{n}']['mixed']
            trials = ([22,24,42,44] if warps<8 else [22])
            for h in [b-1,round(.91*b),round(.70*b),round(.12*b),4]:
                p,_=plan(b,h)
                def run(code):
                    op.fn=load(lib if code else 'a4')
                    return op(x[:b],p,config=(warps,code or width),gated=k==8192)
                gold=run(0)
                for code in trials:
                    assert torch.equal(run(code),gold),(lib,k,n,b,h,code)
                us=measure({str(t):lambda t=t:run(t) for t in [0]+trials},repeat=24)
                entry=dict(b=b,h=h,k=k,n=n,us=us)
                data.append(entry)
                print(entry)
                (OUT/'result.json').write_text(json.dumps(data))

if __name__=='__main__':
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        test(sys.argv[1])
