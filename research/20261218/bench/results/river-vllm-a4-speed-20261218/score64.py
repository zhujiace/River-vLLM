from pathlib import Path
from hashlib import sha256
import sys,json
d=Path(__file__).resolve().parent
base=d.with_name('river-vllm-b1-tails-20261217')
sys.path.insert(0,str(base))
from score import read,load_inputs,validate_group,spec_hash,sampling_options,evaluate,paired_delta
rows=load_inputs(128)
res={}
for b in [64,128]:
    pair={}
    for name in ('native','delay'):
        path=d/f'check-{name}-{b}'
        assert (path/'status').read_text().splitlines()[1].startswith('0 ')
        meta=read(path/'metadata.json')
        assert meta['hashes']==sha256((path/'source.sha256').read_bytes()).hexdigest()
        assert (meta['name'],meta['threshold'],meta['b'],meta['sampling'])==(name,.8,b,sampling_options())
        groups=[]
        for i in range(len(rows)//b):
            g=read(path/f'group-{i:03}.json')
            validate_group(g,spec_hash(meta),i,rows[i*b:(i+1)*b])
            groups.extend(dict(requests=[r]) for r in g['requests'])
        data=evaluate(groups,rows)
        print(b,name,data['flex'],data['strict'],data['capped'],data['repeat'])
        pilot=evaluate(groups[:64],rows[:64])
        data['first64']={key:pilot[key] for key in ('flex','strict','marks')}
        data.pop('examples')
        pair[name]=data
    pair['delta']={m:paired_delta(pair['native']['marks'][m],pair['delay']['marks'][m],1) for m in ('flexible','strict')}
    res[b]=pair
(d/'batch-paired.json').write_text(json.dumps(res))
