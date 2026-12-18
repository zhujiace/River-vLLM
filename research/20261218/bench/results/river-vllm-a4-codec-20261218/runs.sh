#!/usr/bin/env bash
set -euo pipefail
d=$(dirname "$0")
until test -f "$d/other02/status" && test "$(wc -l < "$d/other02/status")" -eq 2; do sleep 2; done
tail -1 "$d/other02/status" | grep '^0 '
python -B "$d/policy.py"
for b in 64 128; do
  bash "$d/lean_launch.sh" "codec-$b" "$d/bound.py" "$b"
done
