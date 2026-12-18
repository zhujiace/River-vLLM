#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
cd "$d/../../.."
exec 8>"$d/queue.lock"
flock 8
for name in river a32 b6144; do
    echo "$(date -Is) start $name 80"
    bash "$d/launch.sh" "$name-80-01" "$d/infer.py" "$name" 80 64
done
echo "$(date -Is) complete"
