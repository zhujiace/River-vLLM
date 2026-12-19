import json
import torch
from pathlib import Path
from micro import SHAPES, setup, measure, OUT
from layout import stripe
from ready4 import Project, load

def main():
    torch.manual_seed(74)
    cfg=json.loads(Path(__file__).with_name('config.json').read_text())
    result={}
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_properties(0))
    for b in (64,128):
        for k,n in SHAPES:
            x,w,q,s,*_=setup(k,n,b)
            ref=Project(w,q,s,'tail')
            op=Project(w,q,s,'packed')
            stripe(ref)
            stripe(op)
            key=f'{b}-{k}-{n}'
            warps,width=cfg[key]['tail']
            gated=k==8192
            if gated:
                x=torch.randn(b,2*k,dtype=torch.bfloat16,device='cuda')
            def original():
                if gated:
                    u=x.new_empty(b,k)
                    torch.ops._C.silu_and_mul(u,x)
                else:
                    u=x
                return ref(u,tail=True,config=(warps,width))
            truth=original()
            fn={'old':original}
            for mode in (11,12,14,21,22,24,41,42):
                if warps==8 and mode in (14,24,42):
                    continue
                f=lambda mode=mode: op(x,tail=True,gated=gated,config=(warps,mode))
                got=f()
                assert torch.equal(truth,got), (key,mode,(truth-got).abs().max())
                fn[str(mode)]=f
            result[key]=[measure(fn,repeat=48) for _ in range(3)]
            print(key,result[key])
            torch.cuda.empty_cache()
    (OUT/'result.json').write_text(json.dumps(result,indent=1))

with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
    main()
