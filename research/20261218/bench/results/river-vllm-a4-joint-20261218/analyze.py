import json
from pathlib import Path
from statistics import mean
root=Path(__file__).resolve().parent
p=root.with_name('river-vllm-a4-small-20261218')
read=lambda path:json.loads(path.read_text())
raw=read(root/'raw.json')
verified=read(root/'verified.json')
assert len(raw)==len(verified)==105
weights=sum(v['weights'] for v in verified)
assert weights==912261120
modes={}
for r in map(str,range(8,13)):
    rows=[v['modes'][r] for v in raw]
    layers=[sum(v['size'] for v in rows[i:i+7])/2**20 for i in range(0,105,7)]
    modes[r]=dict(layer_mib=layers,avg=mean(layers),bits=mean(layers)/7.25,exceptions=sum(v['exceptions'] for v in rows)/weights,tiles=sum(v['tiles_with_exceptions'] for v in rows)/(weights/1024))
assert abs(sum(v['bytes'] for v in verified)/2**20/15-modes['8']['avg'])<1.e-7
out=dict(verified=weights,modes=modes,work={})
for b,y in read(p/'summary.json')['timing'].items():
    mode=min(['lean','small'],key=lambda key:y[key]['tpot'])
    gap=y[mode]['tpot']-y['full']['tpot']
    audit=read(p/f'{mode}-{b}/result.json')['audit']
    steps=[row for a in audit for row in a['depths']]
    freq=[mean(min(row)<=i<max(row) for row in steps) for i in range(1,16)]
    assert abs(sum(freq)-y[mode]['mixed'])<1e-7
    saved=sum((145.90625-size)*f for size,f in zip(modes['8']['layer_mib'],freq))
    full=116*16
    old=116*mean(map(max,steps))+29.90625*(16-mean(map(min,steps)))
    scenarios={}
    for bw in [600,800]:
        ideal=saved*2**20/1e6/bw
        scenarios[bw]=dict(ms=ideal,budget_us=(ideal-gap)*1000/sum(freq))
    out['work'][b]=dict(mode=mode,TPOT_gap=gap,mixed=sum(freq),mix_frequency=freq,old=old,new=old-saved,full=full,saved=saved,zero_cost_GBs=saved*2**20/1e6/gap,scenarios=scenarios)
(root/'summary.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out['work'],indent=2))
for k,m in modes.items():
    print(k,m['avg'],m['bits'],m['exceptions'],m['tiles'])
