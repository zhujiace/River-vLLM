"""Bit-compare before timing, including odd counts, gated activation, and both batch sizes."""
import json
from pathlib import Path
import sys

import torch
from micro import setup, SHAPES, OUT, measure
from check import plan
from native4 import Project, load

root=Path(__file__).parent
configs=json.loads((root/'config.json').read_text())
old=json.loads((root/'chosen.json').read_text())

def run(names):
    torch.manual_seed(54321)
    data=[]
    for k,n in SHAPES:
        x,w,q,s,*_=setup(k,n,128)
        if k==8192:x=torch.cat([x,torch.randn_like(x)],1)
        proj=Project(w,q,s)
        if "affine" in names:proj.prepare_affine()
        for b in (64,128):
            key=f'{b}-{k}-{n}'
            c=old[key]
            warps=configs[key]['mixed'][0]
            for l in (1,4,6,8,9,12,16,19,b//2,b-11,b-4):
                p,_=plan(b,b-l)
                def func(lib):
                    proj.fn=load(c['lib'] if lib=='old' else lib)
                    return proj(x[:b],p,config=(warps,c['code']),gated=k==8192)
                ref=func('old')
                for lib in names:
                    actual=func(lib)
                    assert torch.equal(ref,actual),(key,lib,l,(ref!=actual).sum().item())
                us=measure({lib:lambda lib=lib:func(lib) for lib in ['old',*names]},repeat=32)
                data.append(dict(b=b,k=k,n=n,l=l,us=us))
                print(key,l,us)
                (OUT/'result.json').write_text(json.dumps(data))

if __name__=='__main__':
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        run(sys.argv[1:])
