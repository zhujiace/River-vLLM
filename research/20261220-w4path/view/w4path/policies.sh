#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
specs=$(python3 - <<'PY'
import json
rows=[["pool",256,64,70,256,p,100,"fixed",0] for p in range(29)]
rows.extend([["pool",256,b,t,256,28,100,kind,1] for b in (64,128) for t in (50,70,80) for kind in ("varied","aligned")])
print(json.dumps(rows))
PY
)
POOL_KV=4.75 bash station_launch.sh "$1" integrated.py 12 1 "$specs"
