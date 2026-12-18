from pathlib import Path
import json
from statistics import mean

root=Path(__file__).parent
read=lambda name: json.loads((root/name).read_text())
old=read('chosen.json')
configs={}
for key in old:
    result={}
    for label,items in [('small',['few01','stripe01','flex02']),('other',['stripe01','flex02'])]:
        ratios=[(1.,old[key]['lib'],old[key]['code'])]
        for name in items:
            r=read(name+'/result.json')[key]
            # Re-bin each trace for this particular range of counts.
            b=int(key.split('-')[0])
            trace=json.loads((root.with_name('river-vllm-a4-mix-20261218')/f'opt-{b}/result.json').read_text())
            hist={}
            for a in trace['audit']:
                for row in a['depths']:
                    for i in range(min(row),max(row)):
                        l=sum(d<=i for d in row)
                        if (l<16)!=(label=='small'):continue
                        nearest=min(r['trials'],key=lambda v:abs(int(v)-l))
                        hist[nearest]=hist.get(nearest,0)+1
            for mode in r['avg']:
                if mode=='0':continue
                ratio=sum(w*r['trials'][l][mode] for l,w in hist.items())/sum(w*r['trials'][l]['0'] for l,w in hist.items())
                ratios.append((ratio,name[:-2],int(mode)))
        ratio,lib,code=min(ratios)
        if ratio>.992:ratio,lib,code=ratios[0]
        assert code!=242
        print(key,label,lib,code,round(ratio,3))
        result[label]=dict(lib=lib,code=code,ratio=ratio)
    configs[key]=result
(root/'pick.json').write_text(json.dumps(configs,indent=2))
