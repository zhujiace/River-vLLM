#!/usr/bin/env bash
set -eu
d=$(dirname "$0")
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
exec taskset -c 8-11 /newdata/conda/envs/riverllm/bin/python -B "$d/score.py" "$@"
