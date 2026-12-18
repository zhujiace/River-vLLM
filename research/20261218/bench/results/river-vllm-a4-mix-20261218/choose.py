"""Weight synthetic splits by nearest row count in the frozen audit trace."""
from collections import Counter,defaultdict
import json
from pathlib import Path

root=Path(__file__).resolve().parent
prior=root.with_name('river-vllm-a4-speed-20261218')
read=lambda f: json.loads(f.read_text())
out={}
for b in [64,128]:
    hist=Counter(sum(d>i for d in step) for a in read(prior/f'a4-{b}-r1/result.json')['audit']
                 for step in a['depths'] for i in range(1,16))
    results=defaultdict(dict)
    for folder,lib in [('tune2','wide'),('tune3','mix')]:
        assert (root/folder/'status').read_text().splitlines()[-1].startswith('0 ')
        for case in read(root/folder/'result.json'):
            if case['b']!=b:continue
            key=f"{b}-{case['k']}-{case['n']}"
            results[key].setdefault(case['h'],{}).update({lib+c:v/case['us']['0'] for c,v in case['us'].items() if c!='0'})
    for key,rows in results.items():
        weights=Counter()
        for h,num in hist.items():
            if 0<h<b:
                weights[min(rows,key=lambda r:abs(r-h))]+=num
        ratio={c:sum(weights[h]*rows[h][c] for h in rows)/sum(weights.values()) for c in next(iter(rows.values()))}
        winner=min(ratio,key=ratio.get)
        choice=winner if ratio[winner]<.985 else 'a400'
        out[key]=dict(ratios=ratio,weights=weights,lib=choice[:-2],code=int(choice[-2:]))
        print(key,choice,{c:round(r,3) for c,r in ratio.items()})
(root/'chosen.json').write_text(json.dumps(out,indent=2))
