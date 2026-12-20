"""Audit each scale independently, then count EOS-clipped answers and paired changes."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from answers import EOS, SOURCE, VOCAB, Tokenizer, extract_answer

def report(d):
    assert (d/'status').read_text().splitlines()[-1].startswith('0 ')
    assert 'expanded INT4 output match' in (d/'worker.log').read_text()
    prefix=json.loads((d/"prefix.json").read_text())
    assert prefix==json.loads(Path('quality/prefix.json').read_text())
    examples={r["index"]:r for r in json.loads(SOURCE.read_bytes())["rows"]}
    targets=[extract_answer(examples[i]["answer"]) for i in prefix["indices"]]
    tok=Tokenizer.from_file(str(VOCAB))
    steps,repeats,specs=json.loads((d/"spec.json").read_text())
    _,_,original=json.loads(Path('quality/spec.json').read_text())
    rows=[]
    for idx,spec in enumerate(specs):
        mode,p,b,t=spec[:4]
        prev=original.index(spec)
        for version in ('g32','g64','g128'):
            records=[]
            for turn in range(repeats+1):
                name=f'{version}-{idx:03}-{turn:02}'
                row=json.loads((d/f'run-{name}.json').read_text())
                with np.load(d/f'events-{name}.npz') as f:
                    np.testing.assert_allclose(np.diff(f['times'],axis=1).mean()/1e6,row['mean'])
                    if turn==0:anchor={k:f[k] for k in ('tokens','depths','trace')}
                    for k,v in anchor.items():np.testing.assert_array_equal(f[k],v)
                if turn<repeats:records.append(row)
            if version=='g32':
                with np.load(f'quality/events-new-{prev:03}-00.npz') as f:
                    for k,v in anchor.items():np.testing.assert_array_equal(f[k],v)
                baseline=anchor['tokens']
            done=0
            right=[]
            for first,tail,target in zip(prefix['first'],anchor['tokens'],targets):
                ids=[first]+tail.tolist()
                end=next((i for i,x in enumerate(ids) if x in EOS),len(ids))
                done+=end<len(ids)
                text=tok.decode(ids[:end],skip_special_tokens=True)
                right.append(extract_answer(text)==target)
            right=np.array(right)
            if version=='g32':ref=right
            vals=[round(np.mean([r[k] for r in records]),4) for k in ('mean','rate','depth')]
            changed=np.any(anchor['tokens']!=baseline,axis=1).sum()
            rows.append([b,mode,version,*vals,right.sum(),round(100*right.mean(),2),done,changed,(ref&~right).sum(),(right&~ref).sum()])
            print(*rows[-1])
    with (d/'answers.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['b','mode','variant','mean','rate','depth','correct','accuracy_pct','EOS','changed_fixed_sequences','lost','gained'])
        w.writerows(rows)
if __name__=='__main__':report(Path(sys.argv[1]))
