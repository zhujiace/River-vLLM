"""Reconcile profiler-free times with frozen generation traces."""
import csv
from collections import Counter
import json
from pathlib import Path
import re
from statistics import mean,median
import subprocess
import sys

root=Path(__file__).resolve().parent
previous=root.with_name('river-vllm-a4-mix-20261218')
read=lambda f:json.loads(f.read_text())
partial='--partial' in sys.argv
data=dict(timing={},live={},splits={},pairs={},runs=[],interference=[],counts={})
def done(folder):
    status=folder/'status'
    ok=status.exists() and len(status.read_text().splitlines())==2 and status.read_text().splitlines()[1].startswith('0 ')
    if not ok:
        if partial:return False
        raise ValueError(folder)
    if not partial:
        subprocess.run(['sha256sum','--check','--quiet',folder/'source.sha256'],cwd=root.parents[2],check=True)
    assert (folder/'commits').read_text()==(previous/'opt-64/commits').read_text()
    pids=set(re.findall(r'MainProcess pid=(\d+)',(folder/'worker.log').read_text()))
    for line in (folder/'pmon.log').read_text().splitlines():
        a=line.split()
        if len(a)<13 or not a[0].isdigit() or a[4]!='C' or a[5] in ('0','-') or a[3] in pids:continue
        if pids or 'python' not in a[-1]:data['interference'].append([folder.name,line])
    if folder.parent==root:
        first,last=status.read_text().splitlines()
        data['runs'].append([first,last.split()[1],folder.name])
    return True

def ids(batch):
    return [(r['index'],r['token_ids']) for r in batch['requests']]

def stats(b,folder,key,base):
    if not done(folder):return
    r=read(folder/'result.json')
    assert r['b']==b and r['threshold']==.8 and r['sha256']==base['sha256']
    assert len(r['rounds'])==3 and len(r['audit'])==256//b
    assert r['info']['capacities']==[b] and r['info']['num_blocks']==b*64
    t=[]
    for series in r['rounds']:
        req=[x for batch in series for x in batch['requests']]
        assert len(req)==256 and all(len(x['token_ids'])==128 for x in req)
        for j,batch in enumerate(series):
            assert ids(batch)==ids(r['rounds'][0][j])
            if key!='full':assert ids(batch)==ids(base['rounds'][0][j])
            else:assert [a for a,v in ids(batch)]==[a for a,v in ids(base['rounds'][0][j])]
        t.append(mean(x['decode_s'] for x in req)*1000/127)
    assert all(a['phases'][1:]==[[0,b,b]]*127 and len(a['depths'])==127 for a in r['audit'])
    steps=[v for a in r['audit'] for v in a['depths']]
    if key!='full':assert r['audit']==base['audit']
    else:assert all(v==[16]*b for v in steps)
    req=[x for series in r['rounds'] for batch in series for x in batch['requests']]
    out=dict(tpot=mean(t),rounds=t,tps=b*1000/mean(t),depth=mean(map(mean,steps)),
             mixed=mean(max(s)-min(s) for s in steps),pure=16-mean(map(max,steps)),
             ttft=1000*mean(x['ttft_s'] for x in req),
             wall=1000*mean(batch['wall_s'] for series in r['rounds'] for batch in series),
             peak=r['peak_bytes']/2**30,graph=r['info']['graph_pool_bytes']/2**30)
    data['timing'][b][key]=out
    print(b,key,*(round(out[k],4) for k in ('tpot','tps','depth','peak')))

for name in ['tiny01','affine01','flex02','stripe01','few01','late01','pairs','check01','check02']:
    if done(root/name) and name.startswith('check'):
        data['splits'][name]=sum(v for k,v in read(root/name/'result.json'))
        assert data['splits'][name]==776
for b in (64,128):
    base=read(previous/f'opt-{b}/result.json')
    hist=Counter(sum(d<=i for d in row) for a in base['audit'] for row in a['depths'] for i in range(min(row),max(row)))
    data['counts'][b]=dict(total=sum(hist.values()),upto8=sum(v for h,v in hist.items() if h<=8),upto15=sum(v for h,v in hist.items() if h<16),late=sum(v for h,v in hist.items() if b-h<16))
    data['timing'][b]={}
    stats(b,previous/f'opt-{b}','old',base)
    for mode in ('full','switch','small','lean'):
        stats(b,root/f'{mode}-{b}',mode,base)
    tab=data['timing'][b]
    for row in tab.values():
        row.update(vs_full=100*(row['tpot']/tab['full']['tpot']-1),vs_old=100*(row['tpot']/tab['old']['tpot']-1))
    data['pairs'][b]={m:mean(median(j['times'][m]) for j in read(root/'pairs'/f'b{b}.json')) for m in ('bf','old','new')}
    for kind in ['live','verify']:
        folder=root/f'{kind}-{b}'
        if done(folder):
            records=read(folder/'checks.json')
            assert all(r['matched'] for r in records)
            assert {r['rows'] for r in records}=={b,b-7,7}
            data['live'][folder.name]=sum(r['rows'] for r in records)
data['runs'].sort()
assert all(x[1]<=y[0] for x,y in zip(data['runs'],data['runs'][1:]))
print(data['live'],len(data['runs']),data['interference'][:2])
if not partial:
    (root/'summary.json').write_text(json.dumps(data,indent=2))
    with (root/'speed.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['b','variant',*tab['old'].keys()])
        writer.writeheader()
        for b,table in data['timing'].items():
            for v,row in table.items():writer.writerow(dict(b=b,variant=v,**row))
