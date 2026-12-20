"""Check frozen code, GPU activity and matched outputs. Run from this directory."""
from pathlib import Path
import json
import sys
import numpy as np

src=Path("../../../River-vLLM/river_vllm")
for run in sys.argv[1:]:
    d=Path(run)
    status=(d/"status").read_text().splitlines()
    assert status[1].split()[0] == '0', run
    saved=d/'source/river_vllm'
    for file in src.iterdir():
        if file.suffix in ('.cpp','.py','.cu'):
            assert file.read_bytes()==(saved/file.name).read_bytes(),(file,run)
    active=set()
    for line in (d/'pmon.log').read_text().splitlines():
        cols=line.split()
        if len(cols)>=14 and cols[5].isdigit() and int(cols[5]):
            active.add((cols[3],cols[13]))
    print(run,'active GPU processes at sampling ticks',sorted(active))
    steps,reps,items=json.loads((d/'spec.json').read_text())
    total=0
    transitions=set()
    for idx,params in enumerate(items):
        if params[0]!='pool':
            continue
        for turn in range(reps+1):
            if run.startswith('policies'):
                continue
            with np.load(d/f'events-legacy-{idx:03}-{turn:02}.npz') as a, np.load(d/f'events-both-{idx:03}-{turn:02}.npz') as b:
                assert a['tokens'].size==params[1]*steps
                total+=a['tokens'].size
                for field in ('tokens','depths','trace','budget','release'):
                    assert np.array_equal(a[field],b[field]),(run,idx,turn,field)
                transitions.update(np.unique(b['depths']).tolist())
                assert np.all(np.diff(b['times'],axis=1)>0)
    if total:
        print(run,'paired output positions',total,'observed gate depths',sorted(transitions))
    else:
        expected={(i,t) for i in range(len(items)) for t in range(reps+1)}
        done=set()
        for file in d.glob('events-*.npz'):
            _,idx,turn=file.stem.split('-')
            done.add((int(idx),int(turn)))
            with np.load(file) as f:
                mask=f['times']>0
                assert ((f['depths'][mask]>=1)&(f['depths'][mask]<=16)).all()
                assert (mask.sum(1)>0).all()
        for file in d.glob('loop-*.npz'):
            _,idx,turn=file.stem.split('-')
            done.add((int(idx),int(turn)))
            with np.load(file) as f:
                mask=f['times']>0
                assert np.all(mask.sum(2)>0) and np.all(mask.sum(2)<=f['plans'])
        assert done==expected
        print('Policy / refill cases',len(items),'runs',len(done))

if 'policies02' in sys.argv[1:]:
    total=0
    for glob in ('events-*.npz','loop-*.npz'):
        for new in sorted(Path('policies02').glob(glob)):
            with np.load(new) as f, np.load(Path('policies01')/new.name) as ref:
                for field in ('tokens','depths'):
                    assert np.array_equal(f[field],ref[field]),(new,field)
                total+=int((f['times']>0).sum())
    print('pre/post norm fusion, matched positions incl. variable lengths & slot reuse',total)
