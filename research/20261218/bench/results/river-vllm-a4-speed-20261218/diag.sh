#!/usr/bin/env bash
set -eu
d=$(dirname "$0")
for b in 64 128; do
    bash "$d/native_launch.sh" "fixed-$b-r1" "$d/fixed.py" "$b"
done
bash "$d/native_launch.sh" quality02 "$d/quality_native.py" native 80 64
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 taskset -c 8-11 /newdata/conda/envs/riverllm/bin/python -B "$d/qscore.py" quality02
