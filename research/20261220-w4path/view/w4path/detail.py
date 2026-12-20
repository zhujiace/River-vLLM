import sys
import numpy as np
from pathlib import Path
for path in sorted(Path(sys.argv[1]).glob("marks-*-00.npy")):
    a = np.load(path)
    x, y = a[:-1,2], a[1:,2]
    d = np.diff(a[:,0])/1e3
    tax = d[(x==1)&(y==2)].mean()
    b = a[:,3].max()
    count = ((x==6)&(y==1101)).sum()
    print(path, b, count, "marker", round(tax,3))
    cost = 0
    names = ["norm1","qkv","rope","attention","out","norm2","gateup","down"]
    for i, name in enumerate(names+["final_norm","head","argmax","flush"]):
        u,v = (1000+i,1001+i) if i<8 else [(6,1101),(1101,1102),(1102,1103),(1103,7)][i-8]
        select = (x==u)&(y==v)
        t = d[select]-tax
        tmax = d[select&(a[:-1,3]==b)]-tax
        print(f"{name} {t.sum()/count:7.2f} us per batch, {tmax.mean():.3f} us full shape")
        cost += t.sum()/count
    total = ((a[-1,0]-a[0,0])/1e3-tax*(len(a)-1))/count
    print("total",total,"other",total-cost)
