"""Materialize and unpack the winning eight-bit delta planes one matrix at a time."""
from pathlib import Path
import time,json
import numpy as np
from reader import tensor
root=Path(__file__).resolve().parent

def tiles(x):
    n,k=x.shape
    return x.reshape(n//16,16,k//64,64).transpose(0,2,1,3).copy().reshape(-1,1024)

def verify(v):
    name=v['part']
    block='mlp' if name in ('gate','up','down') else 'self_attn'
    key=f"model.layers.{v['layer']}.{block}.{name}_proj."
    qkey=key.replace(block,'quant_mlp' if block=='mlp' else 'quant_attn')
    bf=tiles(tensor(key+'weight'))
    w=tensor(qkey+'qweight')
    scales=tensor(qkey+'scales').view('u2').copy()
    shifts=np.arange(0,32,4,dtype='u4')
    q=tiles(((w.T[:,:,None]>>shifts)&15).astype('u1').reshape(v['n'],v['k']))
    desc=v['modes']['8']
    base=np.array(desc['base'],dtype='u2')
    packed=q[:,0::2] | (q[:,1::2]<<4)
    diff=bf-base[q]
    payload=diff.astype('u1')
    high=diff>=256
    mask=np.packbits(high,axis=1,bitorder='little')
    sizes=(high.sum(1)+15)//16*16
    start=(sizes.cumsum()-sizes).astype('u4')
    stream=np.zeros(int(sizes.sum()),dtype='u1')
    def offsets(flags):
        counts=flags.sum(1,dtype='i4')
        prefix=counts.cumsum()-counts
        return np.arange(int(counts.sum()))+np.repeat(start.astype('i8')-prefix,counts)
    stream[offsets(high)]=(diff[high]>>8).astype('u1')
    total=sum(p.nbytes for p in (base,packed,scales,payload,mask,start,stream))
    assert total==desc['size']
    # Decode solely from the stored planes and shape.
    codes=np.empty_like(payload)
    codes[:,0::2]=packed&15
    codes[:,1::2]=packed>>4
    assert np.array_equal(codes,q)
    assert np.array_equal(scales,tensor(qkey+'scales').view('u2'))
    flags=np.unpackbits(mask,axis=1,bitorder='little').view(bool)
    result=payload.astype('u2')
    result[flags]|=stream[offsets(flags)].astype('u2')<<8
    result+=base[codes]
    assert np.array_equal(result,bf)
    return dict(layer=v['layer'],part=name,weights=bf.size,bytes=total)

out=[]
for i in range(105):
    for retry in range(200):
        try:
            row=json.loads((root/'raw.json').read_text())[i]
            break
        except (json.JSONDecodeError,IndexError):
            time.sleep(1)
    else:raise TimeoutError(i)
    out.append(verify(row))
    if len(out)%7==0:
        print(len(out),sum(x['weights'] for x in out),flush=True)
        (root/'verified.json').write_text(json.dumps(out,indent=2))
