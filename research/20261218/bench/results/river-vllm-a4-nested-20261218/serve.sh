#!/usr/bin/env bash
set -euo pipefail
d=$(dirname "$0")
for arg in "$@"; do
    b=${arg%-*}
    mode=${arg#*-}
    bash "$d/lean_launch.sh" "vllm-$arg" "$d/serve.py" "$b" "$mode"
done
