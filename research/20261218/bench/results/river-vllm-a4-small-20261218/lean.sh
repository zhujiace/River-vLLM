#!/usr/bin/env bash
set -eu
d=$(dirname "$0")
python -B "$d/lean_pick.py"
bash "$d/lean_launch.sh" check02 "$d/check_lean.py"
for b in 64 128; do
    bash "$d/lean_launch.sh" lean-$b "$d/lean.py" "$b" 3
done
for b in 64 128; do
    bash "$d/lean_launch.sh" verify-$b "$d/lean_live.py" "$b"
done
