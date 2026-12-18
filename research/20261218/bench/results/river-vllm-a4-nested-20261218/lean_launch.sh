#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
run=$(cd "$(dirname "$0")" && pwd)
cd "$run/../../.."
source bench/results/river-v2-native-ifelse-20261126/env.sh
export PYTHONPATH="$PWD/River-vLLM:$PWD/bench/river_vllm_compare:$PWD/bench/results/river-v2-overlap-dispatch-20261125:$PYTHONPATH"
export TORCH_EXTENSIONS_DIR=/newdata/zjc/vllm032/a4-speed-20261218
exec 9>/newdata/zjc/vllm032/river-intrabatch-gpu1.lock
flock 9
out="$run/$1"
shift
mkdir "$out" "$out/source"
cp "$run"/*.py "$run/raw.json" "$run/compile.sh" "$run/lean_launch.sh" "$run/config.json" "$run/chosen.json" "$run/pick.json" "$run/lean.json" "$out/source"
if test -f "$run/policy.json"; then cp "$run/policy.json" "$out/source"; fi
cp -r River-vLLM/river_vllm River-vLLM/tests River-vLLM/tools "$out/source"
if test -d "$run/kernel"; then cp -r "$run/kernel" "$out/source"; fi
# Use a stable path for identical CUDA/C++ extension inputs to avoid repeat NVCC builds.
cache=$TORCH_EXTENSIONS_DIR/inputs
mkdir -p "$cache"
mkdir -p "$cache/river_vllm"
for file in "$out/source/river_vllm"/*.{py,cpp,cu}; do
    target="$cache/river_vllm/$(basename "$file")"
    cmp -s "$target" "$file" || cp "$file" "$target"
done
export PYTHONPATH="$cache:$PYTHONPATH"
find "$out/source" -type f -print0 | sort -z | xargs -0 sha256sum > "$out/source.sha256"
sha256sum bench/results/{river-v2-native-ifelse-20261126/env.sh,river-v2-overlap-dispatch-20261125/benchmark.py,river-v2-delayed-exit-20261125/measure_delayed.py,river-gptq-thresholds-20261124/inputs.json,river-v2-b64-20261125/inputs.json} >> "$out/source.sha256"
sha256sum bench/results/river-v2-b64-20261125/formal-01/0-bf16/result.json >> "$out/source.sha256"
cat bench/results/river-v2-intrabatch-20261126/assets.sha256 | sed -n "2p" >> "$out/source.sha256"
sha256sum bench/results/river-vllm-a4-small-20261218/{lean-64,small-128}/result.json >> "$out/source.sha256"
cat bench/results/river-vllm-a4-speed-20261218/quality-inputs.sha256 >> "$out/source.sha256"
sha256sum /newdata/Datasets/River-LLM/paper-repro-20261110/inputs.json >> "$out/source.sha256"
sha256sum /newdata/Datasets/River-LLM/cross-domain-20261201/frozen.json >> "$out/source.sha256"
git -C vllm-0320 rev-parse HEAD > "$out/commits"
git -C River-vLLM rev-parse HEAD >> "$out/commits"
nvidia-smi -i 1 --query-gpu=name,uuid,driver_version,memory.free,temperature.gpu,clocks.sm --format=csv > "$out/gpu.csv"
nvidia-smi pmon -i 1 -s um -d 1 -o DT > "$out/pmon.log" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
export RIVER_CASE_DIR="$out"
printf '%q ' bash "$run/lean_launch.sh" "$(basename "$out")" "$@" > "$out/command.sh"
date -Is > "$out/status"
rc=0
taskset -c 16-23 "$VLLM032_PYTHON" -B -u "$@" > "$out/worker.log" 2>&1 || rc=$?
echo "$rc $(date -Is)" >> "$out/status"
tail -15 "$out/worker.log"
exit "$rc"
