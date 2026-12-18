#!/usr/bin/env bash
set -euo pipefail
d=$(dirname "$0")
for th in 80 100; do
  bash "$d/lean_launch.sh" "force2-$th" "$d/forced.py" "$th"
done
