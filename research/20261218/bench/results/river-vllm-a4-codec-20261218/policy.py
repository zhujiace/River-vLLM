"""Keep a new projection only when the two split-size means both improve."""
from collections import defaultdict
import json
from statistics import mean
from pathlib import Path

root=Path(__file__).resolve().parent
data=json.loads((root/'other02/result.json').read_text())
assert len(data)==36
policy={'64-2048-16384':7414,'128-2048-16384':7424}
out={}
for key in sorted({r['key'] for r in data}):
    sub=[r for r in data if r['key']==key]
    times={k:[mean(r['us'][k] for r in sub if r['l']==l) for l in [6,12]] for k in sub[0]['us']}
    choice=min(times,key=lambda k:mean(times[k]))
    if choice!='old' and all(a<b for a,b in zip(times[choice],times['old'])):
        policy[key]=int(choice)
    out[key]=times
    print(key,choice,times[choice],times['old'],policy.get(key))
(root/'other.json').write_text(json.dumps(out,indent=2))
(root/'policy.json').write_text(json.dumps(policy,indent=2))
