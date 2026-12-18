"""Offline reversible joint projection storage. No CUDA timing."""
from pathlib import Path
import json
import hashlib
import numpy as np
from reader import tensor, model,header

root=Path(__file__).resolve().parent
expected=Path('bench/results/river-v2-intrabatch-20261126/assets.sha256').read_text().splitlines()[1].split()[0]
with model.open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest()==expected

def test(layer,part):
    module='mlp' if part in ('gate','up','down') else 'self_attn'
    key=f'model.layers.{layer}.{module}.{part}_proj.'
    quant=key.replace(module,'quant_mlp' if module=='mlp' else 'quant_attn')
    bf=tensor(key+'weight')
    n,k=bf.shape
    raw=tensor(quant+'qweight')
    assert raw.shape==(k//8,n) and tensor(quant+'scales').shape==(k//128,n)
    codes=((raw.T[:,:,None]>>np.arange(0,32,4,dtype=np.uint32))&15).astype(np.uint8).reshape(n,k)
    assert np.array_equal(((codes.reshape(n,k//8,8).astype(np.uint32)<<np.arange(0,32,4,dtype=np.uint32)).sum(2,dtype=np.uint32)).T,raw)
    # Include a 32-bit random-access offset per 1024 weights and round each
    # exception stream to 16 bytes per tile. All other planes are aligned.
    count=n*k
    stats=dict(n=n,k=k,part=part,layer=layer,modes={})
    # Each q gets one base. Find densest contiguous interval of BF16 bit patterns.
    hist=np.bincount((codes.astype(np.int32)*65536+bf).ravel(),minlength=16*65536).reshape(16,65536)
    cs=np.concatenate([np.zeros((16,1),dtype=np.int64),np.cumsum(hist,axis=1)],axis=1)
    for r in [8,9,10,11,12]:
        base=(cs[:,1<<r:]-cs[:,:-(1<<r)]).argmax(1).astype(np.uint16)
        diff=bf-base[codes]
        bad=diff>=(1<<r)
        lo=diff&((1<<r)-1)
        high=(diff[bad]>>r).astype(np.uint8)
        mask=np.packbits(bad.reshape(-1,1024),axis=1,bitorder='little')
        valid=np.unpackbits(mask,axis=1,bitorder='little').reshape(n,k).view(bool)
        recovered=lo.copy()
        recovered[valid]|=high.astype(np.uint16)<<r
        recovered+=base[codes]
        assert np.array_equal(bf,recovered)
        counts=bad.reshape(n//16,16,k//64,64).sum(axis=(1,3))
        assert int(counts.sum())==len(high)
        extra=int(((counts+15)//16*16).sum())
        size=count*(4+r)//8+2*(count//128)+32+mask.nbytes+4*(count//1024)+extra
        stats['modes'][r]=dict(exceptions=len(high),size=size,tiles_with_exceptions=int((counts>0).sum()),extra=extra,base=base.tolist())
    return stats

result=[]
for layer in range(1,16):
    for name in ('gate','up','down','q','k','v','o'):
        result.append(test(layer,name))
    print(layer,[(r,round(sum(v['modes'][r]['size'] for v in result[-7:])/2**20,3)) for r in range(8,13)],flush=True)
    (root/'raw.json').write_text(json.dumps(result))
