"""Match batches, token IDs, gate traces, input hashes and hardware provenance."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import mean,median
import sys
from counter_data import get

root=Path(__file__).resolve().parent
prior=root.with_name('river-vllm-a4-small-20261218')
partial='--partial' in sys.argv
def read(path):
    return json.loads(path.read_text())
def status(p):
    return (p/'status').is_file() and (p/'status').read_text().splitlines()[-1].startswith('0 ')
def audit(folder):
    assert status(folder)
    assert (folder/'commits').read_text()==(prior/'lean-64/commits').read_text()
    assert 'GPU-2d458e88' in (folder/'gpu.csv').read_text()
    for line in (folder/'source.sha256').read_text().splitlines():
        sha,name=line.split('  ',1)
        if name in seen:assert seen[name]==sha
        else:
            with open(name,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha,name
            seen[name]=sha
    for line in (folder/'pmon.log').read_text().splitlines():
        a=line.split()
        if len(a)<13 or not a[0].isdigit() or a[4]!='C' or a[5] in ('0','-'):continue
        if 'python' not in a[-1] and 'MainProcess pid='+a[3] not in (folder/'worker.log').read_text():
            flags.append([folder.name,line])
def speed(directory,b,ref,full=False):
    r=read(directory/'result.json')
    assert r['b']==b and r['threshold']==.8 and r['sha256']==ref['sha256']
    assert len(r['rounds'])==3 and len(r['audit'])==256//b
    assert r['info']['capacities']==[b] and r['info']['num_blocks']==b*64
    req=[]
    rounds=[]
    walls=[]
    for series in r['rounds']:
        part=[x for batch in series for x in batch['requests']]
        assert len(part)==256 and all(len(x['token_ids'])==128 for x in part)
        for j,batch in enumerate(series):
            walls.append(batch['wall_s'])
            for x,y in zip(batch['requests'],ref['rounds'][0][j]['requests'],strict=True):
                assert x['index']==y['index']
                if not full:assert x['token_ids']==y['token_ids']
        rounds.append(mean(x['decode_s'] for x in part)*1000/127)
        req+=part
    if not full:assert r['audit']==ref['audit']
    steps=[v for a in r['audit'] for v in a['depths']]
    assert all(a['phases'][1:]==[[0,b,b]]*127 for a in r['audit'])
    assert len(steps)*b==32512
    return dict(tpot=mean(rounds),rounds=rounds,tps=b*1000/mean(rounds),depth=mean(map(mean,steps)),
        mixed=mean(max(v)-min(v) for v in steps),ttft=1000*mean(x['ttft_s'] for x in req),
        wall=1000*mean(walls),peak=r['peak_bytes']/2**30)
def replay(b):
    payload=read(root/f'replay01/b{b}.json')
    rows=payload['results']
    n=sum(x['steps'] for x in rows)
    m=sum(x['mixed'] for x in rows)
    assert b*n==32512
    tm={k:sum(median(x['times'][k]) for x in rows) for k in rows[0]['times']}
    return dict(steps=n,mixed=m,few=sum(x['few'] for x in rows),checks=payload['checks'],choice=payload['choice'],
        us={k:v/m for k,v in tm.items()},ms_per_step={k:v/n/1000 for k,v in tm.items()},
        wins={k:sum(median(x['times'][k])<median(x['times']['old']) for x in rows) for k in tm},groups=len(rows))
seen={}
flags=[]
data=dict(telemetry=get(root/'counters01'),replay={},speed={},flags=flags,verified=[])
if not partial:
    for name in ['pilot02','pilot04','fixed01','dedicated01','counters01','replay01','other02','codec-64','codec-128','full-64','full-128']:
        audit(root/name)
        data['verified'].append(name)
for b in (64,128):
    if status(root/'replay01') or not partial:
        data['replay'][b]=replay(b)
        print('replay',b,data['replay'][b])
    if not status(root/f'codec-{b}') and partial:continue
    ref=read(prior/f'lean-{b}/result.json')
    stats={key:speed(p,b,ref,key=='full') for key,p in [('full',root/f'full-{b}' if status(root/f'full-{b}') else prior/f'full-{b}'),('lean',prior/f'lean-{b}'),('small',prior/f'small-{b}'),('codec',root/f'codec-{b}')]}
    data['speed'][b]=stats
    print(b,stats)
data['hash_count']=len(seen)
if not partial:
    (root/'summary.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    with (root/'speed.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['batch','method','TPOT_ms','decode_tok_s','depth','mixed','TTFT_ms','wall_ms','peak_GiB'])
        for b,records in data['speed'].items():
            for name,r in records.items():
                w.writerow([b,name,*[r[k] for k in ['tpot','tps','depth','mixed','ttft','wall','peak']]])
    print(len(seen),'hashes',len(flags),'pmon flags')
