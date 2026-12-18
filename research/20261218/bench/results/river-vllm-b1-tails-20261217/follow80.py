"""Check frozen A G32 and matched W4A16 on B1 prompts 65-256."""
from extension import run, read, compare, checks, publish, json, sha256, subprocess
from score import load_inputs, validate_group, spec_hash, sampling_options

def load(source,rows,begin,end):
    stem=f'{source}-80-01'
    folder=run/(('extend-' if begin else '')+stem)
    assert (folder/'status').read_text().splitlines()[1].startswith('0 ')
    subprocess.run(['sha256sum','--quiet','--check',folder/'source.sha256'],check=True,cwd=run.parents[2])
    pilot=read(run/stem/'metadata.json')
    meta=read(folder/'metadata.json')
    assert meta['tail']==source and {**meta,'prompts':pilot['prompts']}==pilot
    assert meta['sampling']==sampling_options() and meta['b']==1 and meta['threshold']==.8
    assert meta['prompts']==[r['prompt_sha256'] for r in rows[:end]]
    data=[]
    for i in range(begin,end):
        f=folder/f'group-{i:03}.json'
        raw=f.read_bytes()
        checks[str(f)]=sha256(raw).hexdigest()
        g=json.loads(raw)
        validate_group(g,spec_hash(meta),i,rows[i:i+1])
        assert len(g['depths'])==len(g['steps'])-1 and all(1<=d<=16 for d in g['depths'])
        data.append(g)
    return data


if __name__=='__main__':
    rows=load_inputs(256)
    ref,trial=[load(name,rows,0,64)+load(name,rows,64,256) for name in ('river','a32')]
    for a,b in zip(ref,trial,strict=True):
        for d,e in zip(a['depths'],b['depths']):
            assert d==e
            if d<16:
                break
    data=dict(questions_65_256=compare(ref[64:],trial[64:],rows[64:]),
              questions_1_256=compare(ref,trial,rows))
    for k,v in data.items():
        print(k,[(r,v[r]['flex'],v[r]['strict'],v[r]['depth'],v[r]['capped'],v[r]['repeat']) for r in ('river','candidate')])
        print([(m,p['delta_pp'],p['cluster_bootstrap_95_pp']) for m,p in v['paired'].items()])
    publish(run/'follow80.json',json.dumps(data,ensure_ascii=False))
    publish(run/'follow80.sha256',''.join(f'{v}  {k}\n' for k,v in checks.items()))
