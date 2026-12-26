#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=''
for feature in avx512f avx512bw; do
    grep -qw "$feature" /proc/cpuinfo || { echo "Missing $feature" >&2; exit 1; }
done
"${CXX:-g++}" -std=c++17 -fPIC -O3 -shared -mavx512f -mavx512bw -mfma \
    -fopenmp -fno-math-errno fp8.cpp -o "libfp8.so.$$"
mv -f "libfp8.so.$$" libfp8.so
