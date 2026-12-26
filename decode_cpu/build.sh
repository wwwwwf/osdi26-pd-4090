#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=""
"${CXX:-g++}" -std=c++17 -O3 -fPIC -shared -mavx512f -mavx512bw -mfma -fopenmp -fno-math-errno \
    -Wall -Wextra routed.cc -o librouted.so
