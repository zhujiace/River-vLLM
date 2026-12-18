"""Reduce whole graph and isolated kernel samples separately."""
import csv,json
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parent
def read(folder):
    rows={}
    with (folder/'metrics.csv').open() as f:
        for row in csv.DictReader(line for line in f if line.startswith('"')):
            k=row['Metric Name'].split('.')[0]
            r=rows.setdefault(int(row['ID']),dict(name=row['Kernel Name']))
            r[k]=float(row['Metric Value'].replace(',',''))
    return list(rows.values())

if __name__=='__main__':
    measures={}
    for folder in sorted(root.glob('graph-*')):
        metrics=read(folder)
        if len(metrics)!=3:continue
        avg={key:round(mean(r[key] for r in metrics),3) for key in metrics[0] if key!='name'}
        measures[folder.name]=dict(avg=avg,metrics=metrics)
        print(folder.name,avg)
    folder=root/'blocks1'
    if (folder/'result.json').exists():
        info=json.loads((folder/'result.json').read_text())
        rows=read(folder)
        print('kernels',len(rows))
        for m in rows:
            print(m['name'][:45],*[round(m[k],2) for k in ['sm__throughput','sm__pipe_tensor_cycles_active','dram__throughput','lts__throughput']],round(m['dram__bytes_read']/2**20,2))
        measures['blocks']=dict(info=info,metrics=rows)
    (root/'counters.json').write_text(json.dumps(measures,indent=2))
