#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=''
cores=${CORES:-8-23}
export OMP_NUM_THREADS=${THREADS:-16}
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
# Keep pthread OpenBLAS workers from inheriting a single bound OpenMP core.
export OMP_PROC_BIND=FALSE OMP_DYNAMIC=FALSE OPENBLAS_MAIN_FREE=1
taskset -c "$cores" bash build.sh
exec taskset -c "$cores" "${PYTHON:-python}" bench.py "$@"
