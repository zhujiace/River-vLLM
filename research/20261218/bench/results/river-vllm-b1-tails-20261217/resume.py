"""After a worker interruption only. Never overwrite attempts or mix configurations."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

run=Path(__file__).resolve().parent
root=run.parents[2]
sys.path.insert(0,str(run.with_name('river-v2-intrabatch-20261126')))
from quality import load_inputs, validate_group, spec_hash

def check(path):
    subprocess.run(['sha256sum','--quiet','--check',path/'source.sha256'],cwd=root,check=True)
    for name in ('infer.py','launch.sh','tails.py'):
        if (path/'source'/name).read_bytes() != (run/name).read_bytes():
            raise ValueError(f'Changed driver {name}. Use a separate experiment.')
    for package in ('river_vllm','tools'):
        for p in (path/'source'/package).glob('*'):
            if p.is_file() and p.read_bytes() != (root/'River-vLLM'/package/p.name).read_bytes():
                raise ValueError(f'Changed source {p.name}. Use a separate experiment.')

def resume(name,tau,n,apply):
    key=f'{name}-{tau}'
    rows=load_inputs(n)
    folders=sorted(run.glob(key+'-[0-9][0-9]'))
    start=0
    spec=None
    for path in folders:
        if not (path/'source.sha256').exists() and not list(path.glob('group-*.json')):
            continue
        check(path)
        if not (path/'metadata.json').exists():
            assert not list(path.glob('group-*.json'))
            continue
        meta=json.loads((path/'metadata.json').read_text())
        assert spec is None or spec==meta
        spec=meta
        assert (meta['tail'],meta['threshold'],len(meta['prompts']))==(name,tau/100,n)
        if meta['scores']:
            assert meta['scores']==hashlib.sha256((run/'cal01/scores.json').read_bytes()).hexdigest()
        for f in sorted(path.glob('group-*.json')):
            assert f.name==f'group-{start:03}.json'
            rec=json.loads(f.read_text())
            validate_group(rec,spec_hash(meta),start,rows[start:start+1])
            assert len(rec['depths'])==len(rec['steps'])-1
            start+=1
    if start==n:
        if not any(line.startswith('0 ') for line in (folders[-1]/'status').read_text().splitlines()):
            raise ValueError('All rows saved but final exit code missing. Audit manually.')
        print(key,'complete')
        return
    target=key+'-'+f'{len(folders)+1:02d}'
    cmd=['bash',str(run/'launch.sh'),target,str(run/'infer.py'),name,str(tau),str(n),str(start)]
    print(' '.join(cmd),flush=True)
    if apply:
        subprocess.run(cmd,cwd=root,check=True)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--apply',action='store_true')
    opts=args.parse_args()
    with (run/'queue.lock').open('a') as queue:
        fcntl.flock(queue,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with Path('/newdata/zjc/vllm032/river-intrabatch-gpu1.lock').open('a') as gpu:
            fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if opts.apply:
            subprocess.run(['sha256sum','--check',run.with_name('river-v2-intrabatch-20261126')/'assets.sha256'],check=True)
        for item in json.loads((run/'matrix.json').read_text()):
            resume(*item,opts.apply)
