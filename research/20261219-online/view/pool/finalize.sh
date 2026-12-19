#!/usr/bin/env bash
# Read completed local runs and rebuild derived outputs only.
set -euo pipefail
cd "$(dirname "$0")"
cases=(smoke02 search01 unique01 fair01 broad01 pressure01 extended01 formal01 large02 bounds01)
python3 -B -m unittest -v test_queue >test.log 2>&1
python3 -B verify.py full-{64,128} common-{64,128}-{65,70,80} "${cases[@]}" >verify.log &
verify_pid=$!
python3 -B equivalence.py >equivalence.log
python3 -B audit.py "${cases[@]}" >audit.log
wait "$verify_pid"
python3 -B tables.py
python3 -B board.py
bash render.sh >render.log
cat audit.log render.log
