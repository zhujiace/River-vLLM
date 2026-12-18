"""Audit trace identity, timing boundaries, profile inputs and source integrity."""
from pathlib import Path
from statistics import mean,median
import hashlib
import json
import subprocess
import csv
import re
import sys
from read_metrics import read as counters

root=Path(__file__).resolve().parent
prior=root.with_name('river-vllm-a4-speed-20261218')
read=lambda f:json.loads(f.read_text())
partial='--partial' in sys.argv
sources=[]
times=[]
external=[]
def check(folder):
    status=(folder/'status').read_text().splitlines()
    assert len(status)==2 and status[-1].startswith('0 '),folder
    assert (folder/'commits').read_text()==(prior/'a4-64-r1/commits').read_text()
    subprocess.run(['sha256sum','--check','--quiet',folder/'source.sha256'],cwd=root.parents[2],check=True)
    for f in (folder/'source/kernel').glob('*.so'):
        if folder.parent==root and (not folder.name.startswith("graph-") or f.name=="a4.so"):
            assert f.read_bytes()==(root/'kernel'/f.name).read_bytes(),f
    if folder.parent==root:
        times.append((status[0],status[-1].split()[1],folder.name))
    pids=set(re.findall(r'MainProcess pid=(\d+)',(folder/'worker.log').read_text()))
    for line in (folder/'pmon.log').read_text().splitlines():
        a=line.split()
        if len(a)<13 or not a[0].isdigit() or a[4]!='C' or a[5] in ['0','-']:continue
        if a[3] in pids: continue
        if pids or 'python' not in a[-1]:external.append([folder.name,line])
    sources.append(str(folder.relative_to(root.parent)))
    return folder

def timing(folder,b):
    data=read(check(folder)/'result.json')
    batches=256//b
    assert len(data['rounds'])==3 and data['threshold']==.8 and data['b']==b
    assert len(data['audit'])==batches and data['info']['capacities']==[b]
    assert all(a['phases'][0][:2]==[b,b] and a['phases'][1:]==[[0,b,b]]*127 for a in data['audit'])
    ids=[]
    tpot=[]
    first=[]
    wall=[]
    for run in data['rounds']:
        reqs=[r for item in run for r in item['requests']]
        assert len(reqs)==256 and all(len(r['token_ids'])==128 for r in reqs)
        ids.append([(r['index'],r['token_ids']) for r in reqs])
        tpot.append(mean(r['decode_s'] for r in reqs)*1000/127)
        first.append(mean(r['ttft_s'] for r in reqs)*1000)
        wall.append(mean(r['wall_s'] for r in run)*1000)
    assert ids[0]==ids[1]==ids[2]
    steps=[s for a in data['audit'] for s in a['depths']]
    assert len(steps)==127*batches
    return dict(tpot=mean(tpot),rounds=tpot,ttft=mean(first),wall=mean(wall),tps=b*1000/mean(tpot),
                depth=mean(map(mean,steps)),mixed=mean(max(s)-min(s) for s in steps),
                pure=16-mean(map(max,steps))),ids[0],data
def blocks(folder):
    rows=counters(check(folder))
    draws=[r for r in read(folder/'result.json') if r['h']<r['b']]
    gemms=[m for m in rows if '::gemm<' in m['name']]
    assert len(draws)==len(gemms)==8
    return [dict(**c,**m) for c,m in zip(draws,gemms)]

for name in ['tune2','tune3','splits','replay']:check(root/name)
assert sum(n for k,n in read(root/'splits/result.json'))==776
result=dict(before=blocks(root/'blocks1'),after=blocks(root/'blocks2'),graph={},timing={},replay={})
for b in [64,128]:
    t={}
    old,ids,raw=timing(prior/f'a4-{b}-r1',b)
    t['old']=old
    t['matched']=read(prior/'summary.json')['table'][str(b)]['fixed16']['tpot']
    for mode in ['a4','bf']:
        folder=check(root/f'graph-{mode}-{b}')
        rows=counters(folder)
        assert len(rows)==3
        assert all(r['name']=='graph' for r in rows)
        result['graph'][folder.name]={k:mean(r[k] for r in rows) for k in rows[0] if k!='name'}
    sample=read(root/f'replay/b{b}.json')
    assert len(sample)==16
    result['replay'][b]={m:mean(median(v['times'][m]) for v in sample) for m in ['bf','old','new']}
    for key in ['opt','bf']:
        folder=root/f'{key}-{b}'
        if partial and (not (folder/'status').exists() or len((folder/'status').read_text().splitlines())<2):continue
        row,newids,new=timing(folder,b)
        assert new['sha256']==raw['sha256'] and [r[0] for r in ids]==[r[0] for r in newids]
        if key=='opt':
            assert ids==newids and new['audit']==raw['audit']
            row['vs_old']=100*(row['tpot']/old['tpot']-1)
            row['vs_matched']=100*(row['tpot']/t['matched']-1)
        else:
            t['opt']['vs_bf']=100*(t['opt']['tpot']/row['tpot']-1)
        t[key]=row
    result['timing'][b]=t
    print(b,t)
times.sort()
assert all(l[1]<=r[0] for l,r in zip(times,times[1:]))
result.update(sources=sources,times=times,external=external)
print('external',len(external),external[:1])
if not partial:
    (root/'summary.json').write_text(json.dumps(result,indent=2))
