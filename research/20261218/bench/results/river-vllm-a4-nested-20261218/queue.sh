#!/usr/bin/env bash
set -euo pipefail
d=$(dirname "$0")
for name in "$@"; do
    r=${name%-*}
    th=${name#*-}
    bash "$d/lean_launch.sh" "quality-$name" "$d/quality_native.py" "$r" "$th" 64
done
