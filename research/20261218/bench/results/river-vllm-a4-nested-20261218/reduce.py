"""Validate completed runs before reconciling B1 and decode performance."""
import json
import csv
from pathlib import Path
import sys
from statistics import mean,median
from hashlib import sha256,file_digest
from counter_data import get
from ppl_stats import summarize

root=Path(__file__).resolve().parent
base=root.with_name('river-vllm-a4-codec-20261218')
old=root.with_name('river-vllm-a4-small-20261218')
read=lambda p:json.loads(p.read_text())
partial='--partial' in sys.argv
seen={}
flags=[]
done=[]
def finished(p):
    return (p/'status').exists() and (p/'status').read_text().splitlines()[-1].startswith('0 ')

def audit(p):
    assert finished(p),p
    assert (p/'commits').read_text()==(base/'full-64/commits').read_text()
    assert 'GPU-2d458e88' in (p/'gpu.csv').read_text()
    done.append(p.name)
    for line in (p/'source.sha256').read_text().splitlines():
        sha,name=line.split('  ',1)
        if name not in seen:
            with open(name,'rb') as f:
                seen[name]=file_digest(f,'sha256').hexdigest()
        assert sha==seen[name],name
    for line in (p/'pmon.log').read_text().splitlines():
        a=line.split()
        if len(a)<13 or not a[0].isdigit() or a[4]!='C' or a[5] in ('0','-'):continue
        if 'python' not in a[-1] and 'MainProcess pid='+a[3] not in (p/'worker.log').read_text():
            flags.append([p.name,line])

def times(p,b,ref):
    r=read(p/'result.json')
    assert r['b']==b and r['threshold']==.8 and r['sha256']==ref['sha256']
    assert len(r['rounds'])==3 and len(r['audit'])==256//b
    assert r['info']['capacities']==[b] and r['info']['num_blocks']==b*64
    times=[]
    requests=[]
    for series in r['rounds']:
        rows=[x for group in series for x in group['requests']]
        assert len(rows)==256 and all(len(x['token_ids'])==128 for x in rows)
        for g,prev in zip(series,ref['rounds'][0],strict=True):
            for x,y in zip(g['requests'],prev['requests'],strict=True):
                assert x['index']==y['index']
                if p.name.startswith('vllm-'):assert x['token_ids']==y['token_ids']
        requests.extend(rows)
        times.append(mean(x['decode_s'] for x in rows)*1000/127)
    if p.name.startswith('vllm-'):
        assert r['audit']==ref['audit']
        assert r['variant']=='nested4-'+p.name.split('-')[-1]
        n=(p/'worker.log').read_text().count('verified fused Gate/Up')
        assert n==(15 if p.name.endswith('online') else 0)
    steps=[row for g in r['audit'] for row in g['depths']]
    assert len(steps)*b==32512 and all(g['phases'][1:]==[[0,b,b]]*127 for g in r['audit'])
    return dict(tpot=mean(times),rounds=times,tps=b*1000/mean(times),depth=mean(map(mean,steps)),
                mixed=mean(max(s)-min(s) for s in steps),few=mean(sum(1<=sum(d<=i for d in s)<16 for i in range(1,16)) for s in steps),
                ttft=mean(x['ttft_s'] for x in requests)*1000,wall=mean(g['wall_s'] for series in r['rounds'] for g in series)*1000,
                peak=r['peak_bytes']/2**30)

def scan():
    data=read(root/'scan01/result.json')
    by={}
    for bits,fit in [(0,False),(4,False),(5,False),(7,False),(7,True),(8,False)]:
        rows=[x for x in data if x['bits']==bits and x['fit']==fit]
        n=sum(x['n']*x['k'] for x in rows)
        assert n==912261120 and len({(x['part'],x['layer']) for x in rows})==105
        by[str(bits)+('fit' if fit else '')]=dict(rel=(sum(x['sse'] for x in rows)/sum(x['denom'] for x in rows))**.5,
          exact=sum(x['exact'] for x in rows)/n,max_err=max(x['peak'] for x in rows))
    return by

def gate(b):
    out={}
    for name in ('gate01','gate02'):
        rows=[v for v in read(root/name/'result.json') if v['b']==b]
        assert len(rows)==6 and len({(r['layer'],r['l']) for r in rows})==6
        out[name]={c:mean(r['us'][c] for r in rows) for c in rows[0]['us']}
    return out

def replay(b):
    payload=read(root/f'trace01/b{b}.json')
    rows=payload['groups']
    n=sum(x['count'] for x in rows)
    assert n==(4608 if b==64 else 1974)
    steps=sum(x['steps'] for x in rows)
    assert steps*b==32512
    tm={k:sum(median(x['times'][k]) for x in rows) for k in ['dense','nested']}
    return dict(steps=steps,count=n,checks=payload['checks'],us={k:v/n for k,v in tm.items()},
        delta_ms=(tm['nested']-tm['dense'])/steps/1000,groups=len(rows),
        wins=sum(median(x['times']['nested'])<median(x['times']['dense']) for x in rows))

data=dict(quality={k:{field:v for field,v in rec.items() if field!='marks'} for k,rec in read(root/'quality.json').items()},
    scan=scan(),perplexity={t:summarize(t) for t in (80,100)},gate={},replay={},speed={},telemetry=[],verified=done,flags=flags)
for b in (64,128):
    data['gate'][b]=gate(b)
    if finished(root/'trace01'):
        data['replay'][b]=replay(b)
        print('trace',b,data['replay'][b])
    dense=root/f'vllm-{b}-dense'
    online=root/f'vllm-{b}-online'
    if partial and not (finished(dense) and finished(online)):continue
    ref=read(dense/'result.json')
    data['speed'][b]={k:times(p,b,ref) for k,p in [('bf',base/f'full-{b}'),('old',old/f'lean-{b}'),('dense',dense),('online',online)]}
    print('decode',b,data['speed'][b])
if finished(root/'counters01'):data['telemetry']=get(root/'counters01')
if not partial:
    for name in ['scan01','quality-r4-80','quality-r4-100','quality-r7-80','quality-r7-100','force2-80','force2-100','gate01','gate02','trace01','counters01','vllm-64-dense','vllm-64-online','vllm-128-dense','vllm-128-online']:
        audit(root/name)
    assert len(data['quality'])==6 and len(data['telemetry'])==8
    data['hash_count']=len(seen)
    for b in (64,128):
        for f in [base/f'full-{b}/result.json',old/f'lean-{b}/result.json']:
            assert sha256(f.read_bytes()).hexdigest() in (f.parent.parent/'final.sha256').read_text()
    (root/'summary.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    with (root/'speed.csv').open('w') as f:
        wr=csv.writer(f)
        wr.writerow(['batch','method','TPOT_ms','decode_tok_s','depth','mixed','few','TTFT_ms','wall_ms','peak_GiB'])
        for b,stats in data['speed'].items():
            for name,s in stats.items():
                wr.writerow([b,name,*[s[k] for k in ['tpot','tps','depth','mixed','few','ttft','wall','peak']]])
    print('hashes',len(seen),'flags',len(flags))
