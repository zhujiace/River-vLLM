#!/usr/bin/env bash
set -euo pipefail
d=$(dirname "$0")
python -B "$d/choose.py"
bash "$d/measure_launch.sh" splits "$d/verify_all.py"
for b in 128 64; do
    bash "$d/measure_launch.sh" opt-$b "$d/optimized.py" "$b"
done
