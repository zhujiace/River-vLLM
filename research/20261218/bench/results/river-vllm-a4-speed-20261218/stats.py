"""Validate matched fixed work, reduce TPOT and separate actual row and step depths."""
import json
from pathlib import Path
from statistics import mean,median
from collections import Counter,defaultdict
import sys
import subprocess

root=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
partial='--partial' in sys.argv
digests={}
inputs={}
table={}
sweep={}
checks={}
intervals=[]
extra=[]
def find(name):
    folder=root/name
    if not (folder/'status').exists() or not (folder/'status').read_text().splitlines()[-1].startswith('0 '):
        if partial:return None
        raise ValueError('Incomplete '+name)
    lines=(folder/'status').read_text().splitlines()
    intervals.append((lines[0],lines[1].split()[-1],name))
    if not partial:
        subprocess.run(['sha256sum','--check','--quiet',folder/'source.sha256'],cwd=root.parents[2],check=True)
        assert (folder/'commits').read_text().splitlines()[1].startswith('5be3116')
        pids={x.split('pid=')[1].split(')')[0] for x in (folder/'worker.log').read_text().splitlines() if '(MainProcess pid=' in x}
        if pids:
            for line in (folder/'pmon.log').read_text().splitlines():
                a=line.split()
                if len(a)>=13 and a[0].isdigit() and a[4]=='C' and a[3] not in pids and a[5] not in ('0','-'):
                    extra.append([name,line])
    return folder

def timing(b,runs):
    stats=[]
    for series in runs:
        requests=[r for item in series for r in item['requests']]
        assert len(requests)==(8 if b==1 else 256)
        assert all(len(r['token_ids'])==128 and 0<r['decode_s'] and r['ttft_s']>=0 for r in requests)
        ids=[r['index'] for r in requests]
        assert inputs.setdefault(b,ids)==ids
        stats.append(dict(tpot=mean(r['decode_s'] for r in requests)*1000/127,
                          ttft=mean(r['ttft_s'] for r in requests)*1000,
                          e2e=mean(item['wall_s'] for item in series)*1000,
                          wall_tps=len(requests)*128/sum(item['wall_s'] for item in series)))
    t={k:mean(r[k] for r in stats) for k in stats[0]}
    t.update(rounds=stats,decode_tps=b*1000/t['tpot'],n=len(ids),unique=len(set(ids)))
    return t

def summarize(b,key,path):
    folder=find(path)
    if not folder:return
    data=read(folder/'result.json')
    assert data['b']==b and digests.setdefault(b,data['sha256'])==data['sha256']
    full=8 if b==1 else 256//b
    assert len(data['audit'])==full and data['threshold']==.8
    assert len(data['rounds'])==(2 if key=='delay' else 3)
    assert data['info']['capacities']==[b]
    for a in data['audit']:
        assert a['phases'][1:]==[[0,b,b]]*127 and a['phases'][0][:2]==[b,b]
        assert len(a['depths'])==127
    t=timing(b,data['rounds'])
    steps=[s for a in data['audit'] for s in a['depths']]
    assert all(len(s)==(1 if key=='bf16' else b) for s in steps)
    assert all((12 if key=='delay' else 1)<=v<=16 for s in steps for v in s)
    head=mean(map(min,steps))
    last=mean(map(max,steps))
    depth=mean(map(mean,steps))
    hist=Counter(d for s in steps for d in s)
    layers=[]
    for i in range(1,17):
        active=[sum(d>=i for d in s)*b/len(s) for s in steps]
        layers.append(dict(layer=i,bf16=mean(active),low=b-mean(active),mixed=mean(0<h<b for h in active),
                           high_only=mean(h==b for h in active),low_only=mean(h==0 for h in active)))
    t.update(first=head,last=last,depth=depth,mixed=last-head,pure=16-last,steps=len(steps),layers=layers,
             hist=dict(sorted(hist.items())),projection_MiB=116*last+29.90625*(16-head),peak=data['peak_bytes'])
    table[b][key]=t
    print(b,key,*(round(t[x],4) for x in ('tpot','decode_tps','first','depth','last','mixed','pure')))

for b in [1,64,128]:
    table[b]={}
    for key in ['bf16','w4a16','a4','delay']:
        if b==1 and key=='delay':continue
        name=key if key!='w4a16' else 'latched' if b==1 else 'hetero'
        summarize(b,key,f'{name}-{b}-r1')
    if b==1:continue
    folder=find(f'fixed-{b}-r1')
    if folder:
        data=read(folder/'result.json')
        assert data['sha256']==digests[b] and len(data['audit'])==2*256//b
        assert len(data['rounds'])==2
        for key in ('fixed11','fixed16'):
            t=timing(b,[[a[key] for a in series] for series in data['rounds']])
            table[b][key]=t
            print(b,key,t['tpot'])
    folder=find(f'live-{b}-r1')
    if folder:
        records=read(folder/'checks.json')
        assert records and all(r['matched'] for r in records)
        checks[b]=sum(r['rows'] for r in records)
for b,variants in table.items():
    if 'bf16' not in variants:continue
    for key,t in variants.items():
        t['vs_bf16_pct']=(t['tpot']/variants['bf16']['tpot']-1)*100
        if 'w4a16' in variants:t['vs_w4a16_pct']=(t['tpot']/variants['w4a16']['tpot']-1)*100
        if 'fixed16' in variants:t['vs_fixed16_pct']=(t['tpot']/variants['fixed16']['tpot']-1)*100

cfg=read(root/'config.json')
for row in read(find('sweep01')/'result.json'):
    b,h=row['b'],row['h']
    a=sweep.setdefault(b,{}).setdefault(h,defaultdict(float))
    key=cfg[f"{b}-{row['k']}-{row['n']}"]['mixed' if h else 'tail']
    for name,src in [('bf16','bf'),('w4a16','mixed' if h else 'marlin'),('a4','w%dn%d'%tuple(key))]:
        a[name]+=row['us'][src]
for name in ('verify01','selected01'):
    folder=find(name)
    if folder:
        values=read(folder/'checked.json')
        assert len(values)==32 and max(row[-1] for row in values)<.003
        checks[name]=max(row[-1] for row in values)
quality=None
if find('quality02') and (root/'quality.json').exists():
    quality=read(root/'quality.json')
elif not partial:
    raise ValueError('Missing quality')
batch_quality={}
for b in (64,128):
    for mode in ('native','delay'):
        find(f'check-{mode}-{b}')
if not partial:
    batch_quality=read(root/'batch-quality.json')
    for b in ('64','128'):
        for mode in ('native','delay'):
            r=batch_quality[b][mode]
            r['first64']={m:sum(r['marks'][m][:64]) for m in ('flexible','strict')}
            assert all(len(r['marks'][m])==128 for m in ('flexible','strict'))
intervals.sort()
assert all(a[1]<=b[0] for a,b in zip(intervals,intervals[1:])),intervals
result=dict(table=table,sha256=digests,micro=sweep,checked=checks,runs=intervals,external_gpu=extra,quality=quality,batch_quality=batch_quality)
print('verified',checks,'cases',len(intervals),'external',len(extra))
if not partial:
    (root/'summary.json').write_text(json.dumps(result,indent=2))
