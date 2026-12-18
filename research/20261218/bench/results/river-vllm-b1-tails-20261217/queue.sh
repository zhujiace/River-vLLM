#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
cd "$d/../../.."
exec 8>"$d/queue.lock"
flock -n 8
for pair in b6144-70 bf16-100 river-70 b4096-70 a32-70 river-50 b6144-50 a32-50; do
    caseid=$pair-01
    if [ -e "$d/$caseid" ]; then
        grep -q '^0 ' "$d/$caseid/status" && test -f "$d/$caseid/group-063.json" && continue
        echo "check incomplete $caseid"; exit 1
    fi
    echo "$(date -Is) launch $caseid"
    bash "$d/launch.sh" "$caseid" "$d/infer.py" "${pair%-*}" "${pair#*-}" 64
done
echo "$(date -Is) finished"
