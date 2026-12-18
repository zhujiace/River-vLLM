#!/usr/bin/env bash
set -eu
d=$(dirname "$0")
source bench/results/river-v2-native-ifelse-20261126/env.sh
"$CUDA_HOME/bin/nvcc" -ccbin "$CXX" -O3 --shared -Xcompiler -fPIC -std=c++17 -arch=sm_86 "$d/kernel/mix.cu" -o "$d/kernel/$1.so" -Xptxas=-v
