"""Layer invocation accounting. Do not interpret this as memory traffic or time.

For the fixed-size closed round (policy 4), every high stage is drained
once per round. It launches only full tiles plus at most one partial tile.
The low stage is reconstructed from which tokens shared an output scan.
"""
import csv
import sys
from pathlib import Path

import numpy as np

from audit import ROOT


def count(r):
    b, idx = int(r["b"]), int(r["idx"])
    with np.load(ROOT / r["run"] / f"events-{idx:03}-00.npz") as f:
        d = f["depths"]
        scans = f["trace"].astype(np.uint32)
        assert np.all(f["times"]>0)
    rows, steps = d.shape
    assert rows % b == 0
    group = scans >> 16
    start = scans & 65535
    if r["policy"] in ("4", "12", "15"):
        assert np.all(start[:,1:].min(0)>group[:,:-1].max(0))
        assert np.all(np.unique(group,return_counts=True)[1]==b)
    layers = np.arange(1,17)
    batch = np.zeros((int(group.max())+1,17),dtype=np.int64)
    np.add.at(batch,(group,d),1)
    buckets = batch.cumsum(1)
    assert np.all(buckets[:,-1] <= b)
    # Number of grouped W4A4 launches after each gate.
    low_calls = (buckets[:,1:16] > 0).sum()
    high = np.sum(d[:,:,None]>=layers,axis=0)
    low = rows-high
    rounded = lambda a: int(((a+b-1)//b).sum())
    high_rounds, low_rounds = rounded(high), rounded(low)
    groups = rows*steps/b
    if r['policy'] in ('4','12','15'):
        assert low_calls >= low_rounds
    if r["policy"] in ("12", "15"):
        # Check the lower bound for each individual layer of each round,
        # including the zero-work and partial last-layer cases.
        for step in range(steps):
            ids = np.unique(group[:,step])
            actual = (buckets[ids,1:16]>0).sum(0)
            minimum = (low[step,1:]+b-1)//b
            assert np.array_equal(actual, minimum), (r['run'],idx,step,actual,minimum)
        assert low_calls == low_rounds
    result = {k:r[k] for k in ('run','b','n','t','policy','wait')}
    result.update(bf_valid=d.mean(), w4_valid=16-d.mean(),
                  bf_round=high_rounds/groups, w4_round=low_rounds/groups,
                  bf_global_min=rounded(high.sum(0))/groups, w4_global_min=rounded(low.sum(0))/groups,
                  w4_actual=low_calls/groups, common_bf=float(r["common_depth"]),
                  common_w4=16-float(r["common_depth"]))
    return result


if __name__=="__main__":
    rec = [count(r) for r in csv.DictReader((ROOT/"metrics.csv").open())
        if r["run"] in sys.argv[1:] and r["traffic"]=="fixed" and r["policy"] in ("4","12","13","15")
        and r["common_gain"]]
    with (ROOT/"calls.csv").open("w") as f:
        w = csv.DictWriter(f,fieldnames=rec[0])
        w.writeheader()
        w.writerows(rec)
    for r in rec:
        if int(r["b"])==128:
            print(r["run"],r["t"],r["policy"],r["wait"],
                  *(round(r[k],2) for k in ("bf_valid","w4_valid","bf_round","w4_round","bf_global_min","w4_global_min","w4_actual","common_bf","common_w4")))
