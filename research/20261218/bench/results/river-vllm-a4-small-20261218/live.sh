#!/usr/bin/env bash
set -eu
d=$(dirname "$0")
for b in 64 128; do
    bash "$d/launch.sh" live-$b "$d/live.py" "$b"
done
