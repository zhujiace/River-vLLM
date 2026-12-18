#!/usr/bin/env bash
# Run from the workspace root. Always create a new sibling directory.
set -euo pipefail
src=$(dirname "$0")
p=bench/results/river-vllm-a4-mix-20261218
d=bench/results/river-vllm-a4-small-repeat-$(date +%Y%m%d-%H%M%S)
mkdir "$d"
mkdir "$d/kernel"
cp "$src"/*.{py,sh,cjs} "$src"/{chosen.json,config.json,board.html} "$d/"
cp "$p/kernel/"{a4,mix,wide}.{cu,so} "$p/kernel/"{share.cuh,hetero.cu} "$d/kernel/"
cp "$src/kernel/"{eight.cuh,route.cu,route4.cu,switch.cpp,switch4.cpp} "$d/kernel/"
sha256sum --check --quiet bench/results/river-v2-intrabatch-20261126/assets.sha256
for file in generate affine flex stripe specialize late lean_gen; do python -B "$d/$file.py"; done
for name in tiny affine flex stripe few late route route4 route5 tail; do
    bash "$d/compile.sh" "$name" > "$d/build-$name.log" 2>&1
done
for b in 64 128; do
    bash "$d/measure_launch.sh" full-$b "$d/full.py" "$b"
    bash "$d/measure_launch.sh" switch-$b "$d/fused.py" "$b" 3
done
for name in tiny affine; do bash "$d/measure_launch.sh" "${name}01" "$d/trial.py" "$name"; done
bash "$d/measure_launch.sh" flex02 "$d/sweep.py" flex
bash "$d/measure_launch.sh" stripe01 "$d/sweep.py" stripe
bash "$d/measure_launch.sh" few01 "$d/few.py" few
python -B "$d/pick.py"
bash "$d/run.sh"
bash "$d/launch.sh" pairs "$d/paired.py"
bash "$d/live.sh"
bash "$d/launch.sh" late01 "$d/last.py" late
bash "$d/lean.sh"
python -B "$d/reduce.py"
python -B "$d/publish.py"
bash "$d/checkpage.sh"
