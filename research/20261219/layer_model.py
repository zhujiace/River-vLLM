"""Reprice the bounded queues with a vLLM decoder-layer microbenchmark."""
from multiprocessing import Pool
from statistics import mean, median
import json
from backlog import root, serve, BF, A4

study = root/'layercost01'
assert (study/'status').read_text().splitlines()[-1].startswith('0 ')
data = json.loads((study/'layers.json').read_text())
assert len(data['lengths'])==128 and min(data['lengths'])>0


def price(key, n):
    return median(row[key] for row in data['times'][str(n)])


for n in range(1,129):
    c = 16*((n+15)//16)
    BF[n], A4[n] = price('bf',c), price('a4',c)


def analyze(key):
    cap, tau = key
    path = root/f'base-{cap}-{tau}' if tau!=80 else root.with_name('river-vllm-a4-small-20261218')/f'lean-{cap}'
    traces = [a['depths'] for a in json.loads((path/'result.json').read_text())['audit']]
    costs = {}
    for h,l,deadline in [(1,1,0)]+[(a,b,d) for d in (1,2,4) for size in (16,32,cap)
                                    for a,b in ((1,size),(size,1),(size,size))]:
        duration, intervals, calls = serve(traces,cap,h,l,deadline)
        assert len(intervals)==32512
        costs[f'{h}-{l}-{deadline}'] = dict(us=round(duration*cap/32512,3),
                    mean=round(mean(intervals),3),p95=round(sorted(intervals)[int(.95*len(intervals))],3),
                    bf16=calls[0],w4a4=calls[1])
    winner = min(costs,key=lambda k:costs[k]['us'])
    ref = costs['1-1-0']
    best = costs[winner]
    full = price('full',cap)*16
    print(cap,tau,winner,round(full),round(ref['us']),round(best['us']),
          round((ref['us']/best['us']-1)*100,2),round((best['p95']/ref['p95']-1)*100,2),
          round((full/best['us']-1)*100,2),flush=True)
    return f'{cap}-{tau}',dict(full=full,winner=winner,costs=costs)


if __name__=='__main__':
    with Pool(4) as pool:
        rows = pool.map(analyze, [(b,t) for t in (70,80,60,65,50,75) for b in (64,128)])
    (root/'layer-model.json').write_text(json.dumps(dict(rows),indent=1))
