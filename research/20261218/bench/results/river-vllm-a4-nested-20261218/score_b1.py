"""Use the unchanged GSM8K scoring wrapper with paired prompts and bootstrap."""
from pathlib import Path
import sys,json
root=Path(__file__).resolve().parent
b1=root.with_name('river-vllm-b1-tails-20261217')
speed=root.with_name('river-vllm-a4-speed-20261218')
sys.path.insert(0,str(b1))
from score import read,load_inputs,validate_group,spec_hash,sampling_options,evaluate,paired_delta
rows=load_inputs(64)
stats={}
groups={}
for name,folder in [('bf',b1/'bf16-100-01'),('native',speed/'quality02')]+[(p.name[8:],p) for p in sorted(root.glob('quality-r*'))]:
    if not (folder/'status').read_text().splitlines()[-1].startswith('0 '):continue
    meta=read(folder/'metadata.json')
    assert meta['sampling']==sampling_options() and meta['b']==1
    data=[]
    for i,row in enumerate(rows):
        g=read(folder/f'group-{i:03}.json')
        validate_group(g,spec_hash(meta),i,[row])
        data.append(g)
    groups[name]=data
    r=evaluate(data,rows)
    r.pop('examples')
    if name.startswith('r'):
        old='bf' if name.endswith('100') else 'native'
        ids=lambda g:g['requests'][0]['token_ids']
        assert all(ids(a)[0]==ids(b)[0] for a,b in zip(groups[old],data))
        r['identical']=sum(ids(a)==ids(b) for a,b in zip(groups[old],data))
        r['paired']={key:paired_delta(stats[old]['marks'][key],r['marks'][key],1) for key in ['flexible','strict']}
    stats[name]=r
    print(name,r['flex'],r['strict'],r['length'],r['depth'],r['capped'],r['repeat'],r.get('identical'),r.get('paired',{}).get('flexible',{}).get('cluster_bootstrap_95_pp'))
(root/'quality.json').write_text(json.dumps(stats))
