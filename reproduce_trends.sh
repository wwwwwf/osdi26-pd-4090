#!/usr/bin/env bash
# Rerun just the paired controls. Original JSONL files are left intact.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=''
export CARDS="${CARDS:-2,1}"
export PYTHON="${PYTHON:-python3}"
prefix="${1:-paired_$(date +%Y%m%d_%H%M%S)}"
[[ "$prefix" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
logs=results/"$prefix"
mkdir -p results
mkdir "$logs"
bash cpu/build.sh
bash run.sh trend_bench.py --out "$prefix/trend_fp8"
bash run.sh bench.py --out "$prefix/trend_confirm" --fp8 --lengths 20480 32768 --modes slp dslp --repeats 6
"$PYTHON" trend_summary.py "$logs/trend_fp8.jsonl" --out "$logs"
"$PYTHON" trend_prefill.py results/trial.jsonl results/fp8.jsonl results/ablation.jsonl "$logs/trend_confirm.jsonl" --out "$logs/trend_prefill.csv"
echo "Results in $logs"
