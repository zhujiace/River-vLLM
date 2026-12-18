#!/usr/bin/env bash
set -eu
d=$(dirname "$0")
for b in 64 128; do
    bash "$d/native_launch.sh" bf-$b "$d/speed.py" bf16 "$b" 80 3
done
