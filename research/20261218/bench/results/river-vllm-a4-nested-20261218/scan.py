import json,torch,numpy as np
from reader import tensor
from pathlib import Path
import os
from nested import encode,rebuild

out=Path(os.environ['RIVER_CASE_DIR'])
@torch.inference_mode()
def main():
    res=[]
    for i in range(1,16):
        for name in ('gate','up','down','q','k','v','o'):
            block='mlp' if name in ('gate','up','down') else 'self_attn'
            prefix=f'model.layers.{i}.{block}.{name}_proj.'
            quant=prefix.replace(block,'quant_mlp' if block=='mlp' else 'quant_attn')
            def read(p):return torch.from_numpy(tensor(p).copy()).cuda()
            w=read(prefix+'weight').view(torch.bfloat16)
            n,k=w.shape
            raw=read(quant+'qweight').view(torch.int32)
            q=(((raw.t()[:,:,None]>>(4*torch.arange(8,device='cuda',dtype=torch.int32)))&15)-8).to(torch.int8).reshape(n,k//128,128)
            s=read(quant+'scales').bfloat16()
            denom=w.float().square().sum().item()
            for bits,fit in [(0,False),(4,False),(5,False),(7,False),(7,True),(8,False)]:
                if bits:
                    gain,t,r=encode(w,q,s,bits,fit)
                    y=rebuild(q,gain,t,r)
                else:
                    y=(q.float()*s.t().unsqueeze(-1)).bfloat16().flatten(1)
                err=w.float()-y.float()
                res.append(dict(layer=i,part=name,n=n,k=k,bits=bits,fit=fit,denom=denom,sse=err.square().sum().item(),
                                peak=err.abs().max().item(),exact=(w==y).sum().item()))
        (out/'result.json').write_text(json.dumps(res))
        print(i,[round((v['sse']/v['denom'])**.5,6) for v in res[-6:]])
    for bits,fit in sorted({(x['bits'],x['fit']) for x in res}):
        g=[x for x in res if (x['bits'],x['fit'])==(bits,fit)]
        print(bits,fit,(sum(x['sse'] for x in g)/sum(x['denom'] for x in g))**.5,
              sum(x['exact'] for x in g)/sum(x['n']*x['k'] for x in g))
main()
