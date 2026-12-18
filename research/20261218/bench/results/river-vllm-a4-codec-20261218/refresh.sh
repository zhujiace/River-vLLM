#!/usr/bin/env bash
set -euo pipefail
d=$(dirname "$0")
until test -f "$d/codec-128/status" && test "$(wc -l < "$d/codec-128/status")" -eq 2; do
  if test -f "$d/other02/status" && grep -qE '^[1-9][0-9]* ' "$d/other02/status"; then exit 1; fi
  if test -f "$d/codec-64/status" && grep -qE '^[1-9][0-9]* ' "$d/codec-64/status"; then exit 1; fi
  sleep 2
done
tail -1 "$d/codec-128/status" | grep '^0 '
for b in 128 64; do
  bash "$d/lean_launch.sh" "full-$b" "$d/full.py" "$b"
done
