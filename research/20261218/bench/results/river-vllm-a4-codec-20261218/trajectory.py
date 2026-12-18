"""Gate/Up-only paired graph replay. Read frozen row IDs, never compute new exit decisions."""
from types import SimpleNamespace
from statistics import median
import json
import sys
import torch
from bench import ROOT,OUT,K,N,encoded,setup,runner,time_graph

PREV=ROOT.with_name('river-vllm-a4-small-20261218')
def traces(b):
    baseline='lean' if b==64 else 'small'
    f=PREV/f'{baseline}-{b}/result.json'
    data=json.loads(f.read_text())
    assert data['threshold']==0.8
    return [row for a in data['audit'] for row in a['depths']]

def routing(b,depth,i):
    hi=[j for j,v in enumerate(depth) if v>i]
    lo=[j for j,v in enumerate(depth) if v<=i]
    rows=hi+[-1]*(-len(hi)%16)+lo
    rows=torch.tensor(rows+[-1]*(b+32-len(rows)),device='cuda',dtype=torch.int32)
    return SimpleNamespace(rows=rows,counts=rows.new_tensor([len(hi),len(lo)])),len(lo)

def measure(weights,b,choice,history):
    data=[]
    tested=set()
    torch.manual_seed(20261218+b)
    for start in range(0,len(history),32):
        work={key:[] for key in ['bf','old',*choice]}
        n=m=0
        for step in history[start:start+32]:
            for i in range(min(step),max(step)):
                w,op,variants=weights[i]
                x=torch.randn((b,K),device='cuda',dtype=w.dtype)
                p,l=routing(b,step,i)
                lib,code=('few',424) if l<16 else ('late',122) if b==64 and b-l<16 else ('stripe',212 if b==64 else 224)
                fn=runner(op,x,p,lib,code)
                work['old'].append(fn)
                work['bf'].append(lambda x=x,w=w: torch.nn.functional.linear(x,w))
                n+=1
                m+=int(l<16)
                for key,variant in choice.items():
                    if l>=16:
                        work[key].append(fn)
                        continue
                    mode=variant//1000
                    alt=runner(variants[mode] if mode else op,x,p,'light',variant)
                    if (key,i,l) not in tested:
                        assert torch.equal(alt().view(torch.int16),fn().view(torch.int16)),(b,i,l,key)
                        tested.add((key,i,l))
                    work[key].append(alt)
        def series(tasks):
            def execute():
                for task in tasks:task()
            return execute
        timings=time_graph({k:series(tasks) for k,tasks in work.items()},rounds=5,repeat=4)
        row=dict(start=start,steps=len(history[start:start+32]),mixed=n,few=m,times=timings)
        data.append(row)
        print(b,start,n,m,{k:round(median(t)/n,2) for k,t in timings.items()})
        (OUT/f'b{b}.json').write_text(json.dumps(dict(choice=choice,results=data,checks=len(tested))))

if __name__=='__main__':
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        config=json.loads(sys.argv[1])
        modes=sorted({v//1000 for c in config.values() for v in c.values()}-{0})
        weights={}
        for i in range(1,16):
            w,op,q=setup(i)
            weights[i]=(w,op,{m:encoded(i,op,q,m) for m in modes})
        print('peak GiB',torch.cuda.max_memory_allocated()/2**30)
        for b in (64,128):
            measure(weights,b,config[str(b)],traces(b))
