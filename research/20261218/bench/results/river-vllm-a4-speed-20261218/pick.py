"""Pick tile shapes by latency aggregate across fixed calibration shapes, without end-to-end timing."""
import json,sys
from pathlib import Path
from collections import defaultdict
run=Path(__file__).resolve().parent
raw=json.loads((run/sys.argv[1]/'result.json').read_text())
entries=defaultdict(dict)
for x in raw:
    entries[f"{x['b']}-{x['k']}-{x['n']}"][x['h']]=x['us']
cfg={}
totals=defaultdict(lambda:defaultdict(float))
for key,us in entries.items():
    names=[n for n in us[0] if n.startswith('w')]
    row={}
    for mode,hs in [('tail',[0]),('mixed',[h for h in us if h])]:
        best=min(names,key=lambda n:sum(us[h][n] for h in hs))
        row[mode]=[int(best[1]),int(best[3])]
        for h in hs:
            acc=totals[(int(key.split('-')[0]),h)]
            for k in ('bf','marlin','mixed'):
                acc[k]+=us[h].get(k,0)
            acc['native']+=us[h][best]
    cfg[key]=row
print(cfg)
for k,v in totals.items(): print(k,dict(v))
(run/sys.argv[2]).write_text(json.dumps(cfg,indent=2))
