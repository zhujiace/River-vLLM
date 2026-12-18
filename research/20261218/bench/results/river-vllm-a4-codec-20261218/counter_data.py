from pathlib import Path
from collections import defaultdict
import csv,json,sys
def get(folder):
    kern=defaultdict(dict)
    for r in csv.DictReader(l for l in (folder/'metrics.csv').read_text().splitlines() if l.startswith('"')):
        if 'gather' in r['Kernel Name']:continue
        entry=kern[r['ID']]
        entry[r['Metric Name'].split('.')[0]]=float(r['Metric Value'])
        entry['kernel']=r['Kernel Name'][:80]
    rows=json.loads((folder/'result.json').read_text())
    assert len(kern)==len(rows)
    for rec,m in zip(rows,kern.values()):
        rec.update(m)
        rec.update(dram_mib=m['dram__bytes_read']/2**20,l2_mib=m['lts__t_sectors_op_read']/32768,inst_m=m['smsp__inst_executed']/1e6)
        print(rec['b'],rec['method'],*(round(rec[k],2) for k in ['dram_mib','l2_mib','inst_m','sm__warps_active','sm__pipe_tensor_cycles_active','dram__throughput']))
    return rows
if __name__=='__main__':
    get(Path(sys.argv[1]))
