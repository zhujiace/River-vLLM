#!/usr/bin/env bash
set -eu
d=$(dirname "$0")
bash "$d/launch.sh" check01 "$d/compare.py"
for b in 128 64; do
    bash "$d/launch.sh" small-$b "$d/compact.py" "$b" 3
done
