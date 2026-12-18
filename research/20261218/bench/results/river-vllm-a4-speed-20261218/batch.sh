#!/usr/bin/env bash
set -eu
d=$(dirname "$0")
for b in 64 128; do
    for name in native delay; do
        bash "$d/native_launch.sh" "check-$name-$b" "$d/batch_quality.py" "$name" "$b"
    done
done
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 taskset -c 8-11 /newdata/conda/envs/riverllm/bin/python -B "$d/batch_score.py"
