"""Disjoint follow-up on samples 64..255, scored independently of the pilot."""
from score import (run, archive, read, spec_hash, load_inputs, validate_group,
                   sampling_options, evaluate, paired_delta, publish)
import json
from hashlib import sha256
import subprocess

def checked(path,source,tau,n,rows,begin,end):
    status=(path/'status').read_text().splitlines()
    if len(status)!=2 or not status[1].startswith('0 '):
        raise ValueError(f'Unfinished generation {path}')
    meta=read(path/'metadata.json')
    assert meta['b']==1 and meta['threshold']==tau/100 and meta['sampling']==sampling_options()
    assert meta['prompts']==[r['prompt_sha256'] for r in rows[:n]]
    if source=='river':
        assert meta['mode']=='latched'
    else:
        subprocess.run(['sha256sum','--quiet','--check',path/'source.sha256'],check=True,cwd=run.parents[2])
        pilot=read(run/f'{source}-{tau}-01'/'metadata.json')
        assert meta['tail']==source and {**meta,'prompts':pilot['prompts']}==pilot
        assert meta['scores']==sha256((run/'cal01/scores.json').read_bytes()).hexdigest()
    result=[]
    for i in range(begin,end):
        f=path/f'group-{i:03}.json'
        raw=f.read_bytes()
        checks[str(f)]=sha256(raw).hexdigest()
        rec=json.loads(raw)
        validate_group(rec,spec_hash(meta),i,rows[i:i+1])
        if source!='river':
            assert len(rec['depths'])==len(rec['steps'])-1
            assert all(1<=d<=16 for d in rec['depths'])
        result.append(rec)
    return result


def compare(baseline,candidate,rows):
    assert len(baseline)==len(candidate)==len(rows)
    for ref,g in zip(baseline,candidate):
        assert ref['requests'][0]['token_ids'][0]==g['requests'][0]['token_ids'][0]
    a=evaluate(baseline,rows)
    b=evaluate(candidate,rows)
    paired={k:paired_delta(a['marks'][k],b['marks'][k],1) for k in ('flexible','strict')}
    for r in (a,b):
        r.pop('examples')
    return dict(n=len(rows),river=a,candidate=b,paired=paired)

checks={}
if __name__=='__main__':
    rows=load_inputs(256)
    ref=checked(archive/'serial50','river',50,256,rows,0,256)
    pilot=checked(run/'b6144-50-01','b6144',50,64,rows,0,64)
    extra=checked(run/'extend-b6144-50-01','b6144',50,256,rows,64,256)
    for i in range(64):
        assert read(run/'river-50-01'/f'group-{i:03}.json')['requests']==ref[i]['requests']
    follow=compare(ref[64:],extra,rows[64:])
    combined=compare(ref,pilot+extra,rows)
    summary=dict(questions_65_256=follow,questions_1_256=combined)
    for k,v in summary.items():
        print(k,[(r,v[r]['flex'],v[r]['strict'],v[r]['depth'],v[r]['capped'],v[r]['repeat']) for r in ('river','candidate')])
        print([(m,p['delta_pp'],p['cluster_bootstrap_95_pp']) for m,p in v['paired'].items()])
    publish(run/'extension.json',json.dumps(summary,ensure_ascii=False))
    publish(run/'extension.sha256',''.join(f'{v}  {k}\n' for k,v in checks.items()))
