from pathlib import Path
import sys
import json
from hashlib import sha256
d=Path(__file__).resolve().parent
base=d.with_name('river-vllm-b1-tails-20261217')
sys.path.insert(0,str(base))
from score import read, load_inputs, validate_group, spec_hash, sampling_options, evaluate, paired_delta
rows=load_inputs(64)
groups={}
results={}
for name,folder in [('river',base/'river-80-01'),('fake',base/'a32-80-01'),('native',d/sys.argv[1])]:
    meta=read(folder/'metadata.json')
    assert meta['b']==1 and meta['threshold']==.8 and meta['sampling']==sampling_options()
    assert (folder/'status').read_text().splitlines()[1].startswith('0 ')
    data=[]
    for i,row in enumerate(rows):
        g=read(folder/f'group-{i:03}.json')
        validate_group(g,spec_hash(meta),i,[row])
        data.append(g)
    groups[name]=data
    r=evaluate(data,rows)
    r.pop('examples')
    print(name,r['flex'],r['strict'],r['length'],r['depth'],r['capped'],r['repeat'])
    results[name]=r
for name in ('river','fake'):
    identical=0
    for a,b in zip(groups[name],groups['native']):
        ids=lambda g:g['requests'][0]['token_ids']
        assert ids(a)[0]==ids(b)[0]
        identical+=int(ids(a)==ids(b))
        for da,db in zip(a['depths'],b['depths']):
            assert da==db
            if da<16:break
    diff={key:paired_delta(results[name]['marks'][key],results['native']['marks'][key],1) for key in ('flexible','strict')}
    print(name,identical,diff['flexible']['cluster_bootstrap_95_pp'])
    results[name+'_pair']=dict(identical=identical,delta=diff)
(d/'quality.json').write_text(json.dumps(results))
