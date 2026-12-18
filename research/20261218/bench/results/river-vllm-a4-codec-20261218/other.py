"""Profile all additional projections on real weights with the tuned K partition."""
import json
from statistics import median
import torch
import numpy as np
from bench import device,ops,marlin_permute_scales,tensor,Project,stripe,plan,ROOT,OUT,time_graph,load
from compact12 import prepare

def setup(layer,names):
    def get(suffix):
        block='mlp' if names[0]=='down' else 'self_attn'
        if suffix!='weight':block='quant_mlp' if block=='mlp' else 'quant_attn'
        return np.concatenate([tensor(f'model.layers.{layer}.{block}.{p}_proj.{suffix}') for p in names],axis=0 if suffix=='weight' else 1)
    w=device(get('weight').view('i2')).view(torch.bfloat16)
    n,k=w.shape
    q=ops.gptq_marlin_repack(device(get('qweight').view('i4')),size_k=k,size_n=n,num_bits=4,is_a_8bit=False)
    scale=marlin_permute_scales(device(get('scales')).bfloat16(),k,n,128)
    op=Project(w,q,scale,'few')
    stripe(op)
    return op,prepare(op)

def main():
    torch.manual_seed(824)
    cfg=json.loads((ROOT/'config.json').read_text())
    tuned=json.loads((ROOT/'lean.json').read_text())
    data=[]
    for layer in [7,2,11]:
        for names in [('q','k','v'),('o',),('down',)]:
            op,new=setup(layer,names)
            for b in (64,128):
                key=f'{b}-{op.k}-{op.n}'
                gated=op.k==8192
                x=torch.randn((b,op.k*(1+int(gated))),device='cuda',dtype=torch.bfloat16)
                warps=cfg[key]['mixed'][0]
                old=tuned[key]['small']['code']
                for l in [1,6,8,9,12,15]:
                    p=plan(b,b-l)
                    fns={'old':lambda:op(x,p,gated=gated,config=(warps,old))}
                    for code in (212,412,414,222,224):
                        fns[str(code)]=lambda code=code:new(x,p,gated=gated,config=(warps,code))
                    ref=fns['old']().view(torch.int16)
                    for name,fn in fns.items():
                        assert torch.equal(fn().view(torch.int16),ref),(layer,key,l,name)
                    if l not in (6,12):continue
                    times=time_graph(fns)
                    us={k:round(median(v),3) for k,v in times.items()}
                    print(layer,key,l,us)
                    data.append(dict(layer=layer,key=key,l=l,us=us,times=times))
                    (OUT/'result.json').write_text(json.dumps(data))
if __name__=='__main__':
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        main()
