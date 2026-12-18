from pathlib import Path
import os,sys
exe='/usr/local/cuda-12.4/bin/ncu'
metrics=['sm__throughput','sm__pipe_tensor_cycles_active','dram__throughput','lts__throughput','sm__warps_active','sm__cycles_active']
keys=[m+'.avg.pct_of_peak_sustained_elapsed' for m in metrics]+['dram__bytes_read.sum','gpu__time_duration.sum','smsp__inst_executed.sum','lts__t_sectors_op_read.sum']
args=[exe,'--profile-from-start','off','--clock-control','none','--cache-control','none',
      '--metrics',','.join(keys),'--csv','--print-units','base','--log-file',os.environ['RIVER_CASE_DIR']+'/metrics.csv']
if sys.argv[1]=='graph':
    args+=['--graph-profiling','graph']
os.execv(exe,args+[sys.executable,'-Bu',str(Path(__file__).with_name(sys.argv[1]+'_probe.py')),*sys.argv[2:]])
