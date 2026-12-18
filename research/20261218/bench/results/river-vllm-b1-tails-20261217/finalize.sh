#!/usr/bin/env bash
# Offline verification only. Call once all generation processes have exited.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
cd "$d/../../.."
for name in cal01 tensors02 fullwidth01 extend-a32-80-01 extend-river-80-01 extend-b6144-50-01; do
    grep -q '^0 ' "$d/$name/status"
done
python -B "$d/resume.py" | tee "$d/resume-check.log"
test "$(grep -c ' complete$' "$d/resume-check.log")" -eq 13
for manifest in "$d"/*/source.sha256; do sha256sum --check --quiet "$manifest"; done
sha256sum --check --quiet bench/results/river-v2-intrabatch-20261126/assets.sha256
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
for name in score extension follow80; do
    taskset -c 8-11 /newdata/conda/envs/riverllm/bin/python -B "$d/$name.py"
done
sha256sum --check --quiet "$d/extension.sha256" "$d/follow80.sha256"
python -B "$d/diagnostics.py" >"$d/diagnostics.json"
python -B "$d/tables.py" >"$d/tables.md"
python -B "$d/publish.py"
python -B "$d/audit.py" >"$d/audit.json"
bash "$d/check_board.sh" --complete
