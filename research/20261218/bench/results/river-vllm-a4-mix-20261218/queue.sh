#!/usr/bin/env bash
set -eu
d=$(dirname "$0")
for case in tune2 tune3; do
    until [ -f "$d/$case/status" ] && [ "$(wc -l < "$d/$case/status")" -ge 2 ]; do sleep 1; done
    grep -q '^0 ' "$d/$case/status"
done
bash "$d/measure.sh"
