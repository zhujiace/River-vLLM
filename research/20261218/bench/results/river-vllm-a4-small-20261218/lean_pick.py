import json
from pathlib import Path
from collections import Counter

root=Path(__file__).parent
read=lambda f:json.loads(f.read_text())
maps=read(root/'pick.json')
for b in [64,128]:
    trace=read(root.with_name('river-vllm-a4-mix-20261218')/f'opt-{b}/result.json')
    hist=Counter(sum(d<=i for d in row) for a in trace['audit'] for row in a['depths']
                 for i in range(min(row),max(row)))
    for key,result in maps.items():
        if not key.startswith(str(b)+'-'):continue
        for label in ['other','late']:
            times=[]
            for folder in (['stripe01','late01'] if label=='late' else ['stripe01']):
                table=read(root/folder/'result.json')[key]['trials']
                weights=Counter()
                for l,num in hist.items():
                    if l>=16 and (b-l<16)==(label=='late'):
                        weights[min(table,key=lambda j:abs(l-int(j)))]+=num
                for code in next(iter(table.values())):
                    if code=='0':continue
                    us=sum(weights[s]*table[s][code] for s in weights)/sum(weights.values())
                    times.append((us,folder[:-2],int(code)))
            us,lib,code=min(times)
            assert code!=242
            result[label]=dict(lib=lib,code=code)
            print(key,label,lib,code,round(us,3))
(root/'lean.json').write_text(json.dumps(maps,indent=2))
