#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=""
uuid=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
[[ "$uuid" =~ ^GPU-[a-fA-F0-9-]{36}$ ]] || exit 2
export CUDA_VISIBLE_DEVICES="$uuid"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
exec taskset -c "${CORES:-24-31}" "${PYTHON:-python3}" -u bench.py "$@"
