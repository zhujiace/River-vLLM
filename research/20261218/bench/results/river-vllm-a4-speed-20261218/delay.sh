#!/usr/bin/env bash
set -eu
d=$(dirname "$0")
for b in 64 128; do
    bash "$d/native_launch.sh" "delay-$b-r1" "$d/delay.py" "$b"
done
