"""Paired projections at sampled real row splits. Excludes gate, attention and KV."""
import json
from pathlib import Path
from statistics import mean,median
from types import SimpleNamespace
import torch
from micro import OUT,SHAPES,setup
from native4 import Project,load
from select_ops import SmallProject

root=Path(__file__).resolve().parent
cfg=json.loads((root/'config.json').read_text())
tuned=json.loads((root/'chosen.json').read_text())
def main(b):
    torch.manual_seed(418)
    layers=[]
    for k,n in SHAPES:
        x,w,q,s,bf,*_=setup(k,n,b)
        if k==8192:x=torch.cat([x,torch.randn_like(x)],1)
        other=SmallProject(w,q,s)
        other.key=f'{b}-{k}-{n}'
        other.prepare()
        layers.append((Project(w,q,s),x,bf,other))
    frozen=root.with_name('river-vllm-a4-speed-20261218')/f'a4-{b}-r1/result.json'
    audit=json.loads(frozen.read_text())['audit']
    stream=torch.cuda.current_stream()
    results=[]
    # Each case replays four independent projections at every mixed layer in a real step.
    for num in (2,10,18,26,34,42,50,58,66,74,82,90,98,106,114,122):
        step=audit[num//8%len(audit)]['depths'][num]
        plans=[]
        for i in range(min(step),max(step)):
            hi=[j for j,v in enumerate(step) if v>i]
            lo=[j for j,v in enumerate(step) if v<=i]
            h=len(hi)
            rows=hi+[-1]*(-h%16)+lo
            plans.append(SimpleNamespace(small=len(lo)<16,rows=torch.tensor(rows+[-1]*(b+32-len(rows)),device='cuda',dtype=torch.int),
                         counts=torch.tensor([h,b-h],device='cuda',dtype=torch.int)))
        def run(mode):
            for plan in plans:
                for op,x,bf,other in layers:
                    if mode=='bf':
                        if op.k==8192:
                            act=x.new_empty((b,op.k))
                            torch.ops._C.silu_and_mul(act,x)
                            bf(act)
                        else:
                            bf(x)
                    else:
                        key=f'{b}-{op.k}-{op.n}'
                        warps,width=cfg[key]['mixed']
                        if mode=='new':
                            other(x,plan,gated=op.k==8192,config=(warps,width))
                        else:
                            op.fn=load(tuned[key]['lib'])
                            op(x,plan,gated=op.k==8192,config=(warps,tuned[key]['code']))
        graphs={}
        times={}
        for mode in ['bf','old','new']:
            for _ in range(2):run(mode)
            g=torch.cuda.CUDAGraph()
            stream.synchronize()
            g.capture_begin()
            run(mode)
            g.capture_end()
            graphs[mode]=g
            times[mode]=[]
            for _ in range(3):g.replay()
        for repeat in range(6):
            keys=list(graphs)
            for mode in keys[repeat%3:]+keys[:repeat%3]:
                start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                start.record()
                graphs[mode].replay()
                end.record()
                end.synchronize()
                times[mode].append(start.elapsed_time(end))
        results.append(dict(step=num,count=len(plans),times=times))
        (OUT/f'b{b}.json').write_text(json.dumps(results))
    print(b,mean(v['count'] for v in results),{m:mean(median(v['times'][m]) for v in results) for m in times})

if __name__=='__main__':
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        for b in (64,128):
            main(b)
