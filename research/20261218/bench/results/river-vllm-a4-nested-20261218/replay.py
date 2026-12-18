"""Paired replay on all eligible Gate/Up layers in frozen routing traces."""
from statistics import median
import json
import sys
import torch
from bench import ROOT,OUT,K,packed,setup,runner
from types import SimpleNamespace

def plans(b):
    prev=ROOT.with_name('river-vllm-a4-small-20261218')
    fn=prev/('lean-64' if b==64 else 'small-128')/'result.json'
    data=json.loads(fn.read_text())
    assert data['threshold']==.8
    return [step for a in data['audit'] for step in a['depths']]

def measure(work):
    graphs={}
    stream=torch.cuda.current_stream()
    def execute(fns):
        for f in fns:
            f()
    for key,tasks in work.items():
        execute(tasks)
        graph=torch.cuda.CUDAGraph()
        stream.synchronize()
        graph.capture_begin()
        execute(tasks)
        graph.capture_end()
        graphs[key]=graph
        graph.replay()
    times={k:[] for k in graphs}
    for rep in range(6):
        keys=list(graphs)
        for k in keys[::(-1 if rep%2 else 1)]:
            start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            graphs[k].replay()
            end.record()
            end.synchronize()
            times[k].append(1000*start.elapsed_time(end))
    return times

def run(b,weights,recipe):
    records=[]
    steps=plans(b)
    tested=set()
    for start in range(0,len(steps),32):
        tasks={'dense':[],'nested':[]}
        group=steps[start:start+32]
        for depth in group:
            for i in range(min(depth),max(depth)):
                lo=[j for j,v in enumerate(depth) if v<=i]
                if len(lo)>=16:continue
                hi=[j for j,v in enumerate(depth) if v>i]
                p=SimpleNamespace(rows=torch.tensor(hi+[-1]*(-len(hi)%16)+lo+[-1]*16,device='cuda',dtype=torch.int),
                                  counts=torch.tensor([len(hi),len(lo)],device='cuda',dtype=torch.int))
                ref,new=weights[i]
                x=torch.randn(b,K,dtype=torch.bfloat16,device='cuda')
                dense=runner(ref,x,p,'few',424)
                alt=runner(new,x,p,recipe['lib'],recipe['code'])
                if (i,len(lo)) not in tested:
                    assert torch.equal(alt().view(torch.int16),dense().view(torch.int16))
                    tested.add((i,len(lo)))
                tasks['dense'].append(dense)
                tasks['nested'].append(alt)
        t=measure(tasks)
        rec=dict(start=start,steps=len(group),count=len(tasks['dense']),times=t)
        records.append(rec)
        print(b,start,rec['count'],{k:round(median(v)/rec['count'],3) for k,v in t.items()})
        (OUT/f'b{b}.json').write_text(json.dumps(dict(recipe=recipe,checks=len(tested),groups=records)))

if __name__=='__main__':
    torch.manual_seed(123)
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        for key,recipe in json.loads(sys.argv[1]).items():
            weights={i:packed(*setup(i),recipe['code']//1000,recipe['lib']) for i in range(1,16)}
            run(int(key),weights,recipe)
            del weights
