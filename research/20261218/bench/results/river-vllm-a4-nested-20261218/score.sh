#!/usr/bin/env bash
set -eu
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 taskset -c 8-11 /newdata/conda/envs/riverllm/bin/python -B "$(dirname "$0")/score_b1.py"
