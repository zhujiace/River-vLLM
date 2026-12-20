#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for b in 64 128
do
    specs=$(python3 - "$b" <<'PY'
import sys,json
b=int(sys.argv[1])
cases=[["full",6144,b,70,6144,0,8,"fixed",0],["common",6144,b,70,6144,0,8,"fixed",0],["pool",6144,b,70,6144,28,100,"fixed",0]]
cases.extend([["pool",1024,b,t,1024,28,100,"fixed",0] for t in (50,70,80)])
print(json.dumps(cases))
PY
)
    POOL_KV=8.0 bash station_launch.sh "$1$b" fused.py 16 2 "$specs" legacy,both
done
POOL_KV=6.75 bash station_launch.sh "$1private" fused.py 24 4 '[["pool",256,64,70,256,28,100,"fixed",0],["pool",256,128,70,256,28,100,"fixed",0]]' legacy,old,gemm,both private
