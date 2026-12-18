#!/usr/bin/env bash
set -eu
d=$(dirname "$0")
for b in 64 128; do
    bash "$d/native_launch.sh" "live-$b-r1" "$d/verify.py" "$b"
done
