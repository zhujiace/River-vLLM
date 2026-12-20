#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
run=$(cd "$(dirname "$0")" && pwd)
cd "$run/../../.."
source bench/results/river-v2-native-ifelse-20261126/env.sh
export PYTHONPATH="$PWD/River-vLLM:$PWD/bench/river_vllm_compare:$PWD/bench/results/river-v2-overlap-dispatch-20261125:$PYTHONPATH"
export TORCH_EXTENSIONS_DIR=/newdata/zjc/vllm032/queues-20261219
exec 9>/newdata/zjc/vllm032/river-intrabatch-gpu1.lock
flock 9
out="$run/$1"
shift
mkdir "$out" "$out/source"
cp "$run"/cohort.json "$run"/*.py "$run"/*.sh "$out/source"
for f in "$run"/*.{cu,cpp,so}; do if test -f "$f";then cp "$f" "$out/source";fi;done
cp -r River-vLLM/{river_vllm,tests,pyproject.toml} "$out/source"
export TORCH_CUDA_ARCH_LIST=8.6
find "$out/source" -type f -print0 | sort -z | xargs -0 sha256sum > "$out/source.sha256"
sha256sum bench/results/{river-v2-native-ifelse-20261126/env.sh,river-v2-overlap-dispatch-20261125/benchmark.py,river-v2-delayed-exit-20261125/measure_delayed.py,river-gptq-thresholds-20261124/inputs.json,river-v2-b64-20261125/inputs.json} >> "$out/source.sha256"
sha256sum bench/results/river-v2-b64-20261125/formal-01/0-bf16/result.json >> "$out/source.sha256"
git -C vllm-0320 rev-parse HEAD > "$out/commits"
git -C River-vLLM rev-parse HEAD >> "$out/commits"
nvidia-smi -i 1 --query-gpu=name,uuid,driver_version,memory.free,temperature.gpu,clocks.sm --format=csv > "$out/gpu.csv"
nvidia-smi pmon -i 1 -s um -d 1 -o DT > "$out/pmon.log" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
export RIVER_CASE_DIR="$out"
if [[ "${!#}" == private && "$*" == *legacy,old,gemm,both* ]]; then export POOL_KV=6.75; fi
printf "POOL_KV=%q " "${POOL_KV:-5.5}" > "$out/command.sh"
sha256sum /newdata/Datasets/gsm8k-train.parquet /newdata/Datasets/River-LLM/paper-repro-20261110/inputs.json >> "$out/source.sha256"
printf '%q ' bash "$run/station_launch.sh" "$(basename "$out")" "$@" >> "$out/command.sh"
date -Is > "$out/status"
rc=0
entry="$out/source/$(basename "$1")"
shift
taskset -c 16-23 "$VLLM032_PYTHON" -B -u "$entry" "$@" > "$out/worker.log" 2>&1 || rc=$?
echo "$rc $(date -Is)" >> "$out/status"
tail -15 "$out/worker.log"
exit "$rc"
