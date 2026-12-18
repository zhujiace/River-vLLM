"""Inspect BF16 payload and ordinary rounding versus the stored GPTQ codes."""
import numpy as np
import json, struct, sys
from pathlib import Path

model=Path(Path("bench/results/river-v2-intrabatch-20261126/assets.sha256").read_text().splitlines()[1].split('  ')[1])
with model.open('rb') as f:
    header=json.loads(f.read(struct.unpack('<Q', f.read(8))[0]))
    start=f.tell()
def tensor(k):
    v=header[k]
    return np.memmap(model,mode='r',offset=start+v['data_offsets'][0],dtype={'BF16':'<u2','F16':'<f2','I32':'<u4'}[v['dtype']],shape=tuple(v['shape']))
if __name__=='__main__':
    res=[]
    for layer in range(1,16):
        for block,sub in [('mlp','gate'),('mlp','up'),('mlp','down'),('self_attn','q'),('self_attn','k'),('self_attn','v'),('self_attn','o')]:
            p=f'model.layers.{layer}.{block}.{sub}_proj.'
            a=tensor(p+'weight')
            n,k=a.shape
            u=(a>>7)&255
            counts=np.bincount(u.ravel(),minlength=256)
            best=int(np.convolve(counts,np.ones(16),'valid').argmax())
            q=p.replace(block,'quant_attn' if block=='self_attn' else 'quant_mlp')
            code=tensor(q+'qweight')
            scale=tensor(q+'scales')
            err=0
            for i in range(0,k,128):
                x=(a[:,i:i+128].astype('u4')<<16).view('f4')
                raw=code[i//8:i//8+16].T
                stored=((raw[:,:,None]>>np.arange(0,32,4,dtype='u4'))&15).reshape(n,128)
                err+=np.count_nonzero(np.clip(np.rint(x/scale[i//128,:,None].astype('f4'))+8,0,15)!=stored)
            rec=dict(layer=layer,sub=sub,n=n,k=k,err=err,low=best,counts=counts.tolist(),zero=int(((a&32767)==0).sum()))
            res.append(rec)
            print(layer,sub,err/a.size,best,1-sum(counts[best:best+16])/a.size,rec['zero'])
    (Path(__file__).parent/'survey.json').write_text(json.dumps(res))

