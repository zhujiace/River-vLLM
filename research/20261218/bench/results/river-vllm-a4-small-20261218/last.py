"""Weight candidate shapes by the empirical W4A4 count distribution."""
import re
import json
import sys
from pathlib import Path
from collections import Counter
import torch
from trial import old, configs,root
from micro import setup, SHAPES, OUT, measure
from check import plan
from native4 import Project, load

def hist(b):
    src=root.with_name('river-vllm-a4-mix-20261218')/f'opt-{b}/result.json'
    trace=json.loads(src.read_text())['audit']
    return Counter(sum(d<=i for d in s) for a in trace for s in a['depths'] for i in range(min(s),max(s)))

def candidates(b,warps):
    text=(root/'kernel/flex.cu').read_text()
    return [100*int(m)+10*int(c)+int(l) for l,m,c in re.findall(rf'GO\({warps},(\d),(\d),(\d),{b}\)',text) if int(c)<=int(l)]

def test(lib):
    torch.manual_seed(903)
    results={}
    for k,n in SHAPES:
        x,w,q,s,*_=setup(k,n,128)
        if k==8192:x=torch.cat([x,torch.randn_like(x)],1)
        proj=Project(w,q,s)
        alt=proj
        if lib in ('late',):
            import copy
            from layout import stripe
            alt=copy.copy(proj)
            stripe(alt)
        for b in (64,128):
            key=f'{b}-{k}-{n}'
            c=old[key]
            warps=configs[key]['mixed'][0]
            group=hist(b)
            samples=[b-h for h in (1,3,5,6,8,9,11,13,15)]
            weight=Counter()
            for l,v in group.items():
                if b-l>=16:continue
                weight[min(samples,key=lambda s: abs(l-s))]+=v
            configs_now=[0,111,122,144]
            trials={}
            for l in samples:
                plan0,_=plan(b,b-l)
                def func(code):
                    active=alt if code else proj
                    active.fn=load(lib if code else c['lib'])
                    return active(x[:b],plan0,config=(warps,code or c['code']),gated=k==8192)
                ref=func(0)
                for code in configs_now[1:]:
                    actual=func(code)
                    assert torch.equal(ref,actual),(key,code,l,(ref!=actual).sum().item())
                trials[l]=measure({i:lambda i=i:func(i) for i in configs_now},repeat=24)
            avg={i:sum(weight[l]*trials[l][i] for l in samples)/sum(weight.values()) for i in configs_now}
            winner=min(avg,key=avg.get)
            print(key,round(avg[0],2),winner,round(avg[winner],2),round(100*(avg[winner]/avg[0]-1),2))
            results[key]=dict(trials=trials,weight=weight,avg=avg,winner=winner)
            (OUT/'result.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        test(sys.argv[1])
