#!/usr/bin/env bash
set -eu
d=$(dirname "$0")
for b in 64 128 1; do
    bash "$d/native_launch.sh" "a4-$b-r1" "$d/integrate.py" "$b" native 3
done
