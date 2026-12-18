import json, math
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent

def summarize(tau):
    p=root/f'force2-{tau}'
    assert (p/'status').read_text().splitlines()[-1].startswith('0 ')
    records=json.loads((p/'result.json').read_text())
    assert len(records['0'])==48 and sorted(records)==['0','4','7']
    stats={}
    for dataset in ['hellaswag','mbpp','math500','all']:
        by={}
        for bits in ('0','7','4'):
            items=[(x,y) for x,y in zip(records['0'],records[bits],strict=True) if dataset in ('all',x['dataset'])]
            assert all(x['id']==y['id'] and x['prefill']==y['prefill'] and len(x['nll'])==len(y['depths'])==len(y['nll']) for x,y in items)
            n=sum(len(y['nll']) for _,y in items)
            loss=sum(sum(y['nll']) for _,y in items)
            x=np.concatenate([a['depths'] for a,b in items])
            y=np.concatenate([b['depths'] for a,b in items])
            assert len(y)==n
            if tau==100:assert np.all(y==16)
            rng=np.random.default_rng(418)
            diff=np.array([sum(b['nll'])-sum(a['nll']) for a,b in items])
            counts=np.array([len(b['nll']) for a,b in items])
            # Resample reference sequences, keeping equal numbers of tasks.
            blocks=len(items)//16
            ix=np.concatenate([rng.integers(i*16,(i+1)*16,size=(10000,16)) for i in range(blocks)],1)
            delta=np.expm1(diff[ix].sum(1)/counts[ix].sum(1))*100
            by[bits]=dict(tokens=n,ppl=math.exp(loss/n),depth=float(y.mean()),changes=int((x!=y).sum()),
                          mae=float(abs(x-y).mean()),moved_pct=100*float((x!=y).mean()),
                          rel=100*math.expm1(diff.sum()/n),ci=np.percentile(delta,[2.5,97.5]).tolist())
        stats[dataset]=by
        print(tau,dataset,[(b,round(r['ppl'],4),round(r['rel'],3),round(r['depth'],3),round(r['moved_pct'],2)) for b,r in by.items()])
    print('paired CI%',[stats['all'][b]['ci'] for b in ('7','4')])
    return stats
if __name__=='__main__':
    data={}
    for t in [80,100]:
        f=root/f'force2-{t}/status'
        if f.is_file() and f.read_text().splitlines()[-1].startswith('0 '):
            data[t]=summarize(t)
    (root/'perplexity.json').write_text(json.dumps(data,indent=2))
