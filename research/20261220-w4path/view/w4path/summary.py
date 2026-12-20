from pathlib import Path
from collections import defaultdict
import json
import csv
import sys

import numpy as np

def report(d):
    steps, turns, specs = json.loads((d / "spec.json").read_text())
    records = defaultdict(list)
    n = 0
    for i,spec in enumerate(specs):
        anchor = {}
        filenames = sorted(d.glob(f"run-*-{i:03}-*.json"))
        assert filenames
        for name in filenames:
            _,version,ix,turn = name.stem.split('-')
            row = json.loads(name.read_text())
            with np.load(d / f"events-{version}-{ix}-{turn}.npz") as f:
                for field in ("depths","tokens","trace"):
                    if field not in anchor:
                        anchor[field] = f[field]
                    assert np.array_equal(anchor[field],f[field]), (name,field)
                assert f["times"].shape == (spec[1],steps)
                delta=np.diff(f["times"],axis=1)/1e6
                assert (delta>0).all()
                assert np.isclose(row['mean'],delta.mean())
                assert np.isclose(row['p99'],np.percentile(delta,99))
            n += row['tokens']
            assert row['tokens']==steps*spec[1]
            if int(turn)<turns:
                records[i,version].append(row)
    print('checked positions (all variants + audit)',n)
    result = []
    for (i,v),rows in records.items():
        assert len(rows)==turns
        r=rows[0]
        data = [d.name,i,r['mode'],r['n'],r['b'],r['t'],v]
        for key in ('rate','mean','p99','depth'):
            data.append(float(np.mean([x[key] for x in rows])))
        data.extend(r['mean'] for r in rows)
        result.append(data)
        print(*data[:7], ' '.join(f'{x:.3f}' for x in data[7:]))
    with (d/'summary.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['run','idx','mode','n','b','t','variant','tok_s','mean_ms','p99_ms','depth']+[f'mean_{i}' for i in range(turns)])
        w.writerows(result)

if __name__=='__main__':
    for d in sys.argv[1:]:
        report(Path(d))
