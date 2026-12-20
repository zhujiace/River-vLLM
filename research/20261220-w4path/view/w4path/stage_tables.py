"""Reproduce tables after running summary.py on the named performance runs."""
import csv
from pathlib import Path

def read(run):
    with open(f"{run}/summary.csv") as f:
        rows = list(csv.DictReader(f))
    return {(int(r["b"]), int(r["t"]), r["mode"], r["variant"]):
            {k:float(r[k]) for k in r if k not in ("run","mode","variant")} for r in rows}

def pct(a, b):
    return f"{100 * (1-b/a):.2f}%"

def compare():
    data=read("paired02")
    print("|B|阈值|原版|统一分支|再优化 W4A4 投影|再复用共享 KV|相对原版降幅|")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for b in (64,128):
        for t in (50,70,80):
            v=[data[b,t,'pool',s]['mean_ms'] for s in ('legacy','old','gemm','both')]
            print(f"|{b}|{t/100:.1f}|"+''.join(f"{x:.3f}|" for x in v)+pct(v[0],v[-1])+"|")
    print()
    print("|物理批量|模式|TPOT，ms|正序 / 反序 TPOT，ms|吞吐，token/s|P99，ms|平均 BF16 层数|")
    print("|---:|---|---:|---:|---:|---:|---:|")
    lines=[]
    for b in (64,128):
        if not Path(f"supply{b}/summary.csv").exists():
            continue
        data = read(f"supply{b}")
        new = data[b,70,"pool","both"]
        for mode, tag, label in [("full","both","全量 BF16"), ("common","both","共同退出"), ("pool","legacy","旧版动态"), ("pool","both","新版动态")]:
            r=data[b,70,mode,tag]
            print(f"|{b}|{label}|{r['mean_ms']:.2f}|{r['mean_0']:.2f} / {r['mean_1']:.2f}|{r['tok_s']:,.0f}|{r['p99_ms']:.2f}|{r['depth']:.3f}|")
            if r is not new:
                lines.append(f"|{b}|{label}|{pct(r['mean_ms'],new['mean_ms'])}|{100*(new['tok_s']/r['tok_s']-1):.2f}%|")
    print()
    print("|B|新版动态的对照|TPOT 降幅|吞吐增幅|")
    print("|---:|---|---:|---:|")
    print(*lines,sep='\n')
    if Path("private01/summary.csv").exists():
        print()
        print("|无共享页|旧版动态|统一分支|新版动态|投影带来的降幅|总体降幅|")
        print("|---:|---:|---:|---:|---:|---:|")
        data=read("private01")
        for b in (64,128):
            v=[data[b,70,"pool",s]["mean_ms"] for s in ("legacy","old","both")]
            print(f"|{b}|"+''.join(f"{x:.3f}|" for x in v)+pct(v[1],v[2])+"|"+pct(v[0],v[2])+"|")

if __name__=="__main__":
    compare()
