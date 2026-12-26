#!/usr/bin/env bash
# Rebuild + repeat the real-checkpoint experiments on the 4090 server.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=""
export PYTHON="${PYTHON:-python3}"
export CARDS="${CARDS:-2,1}"
prefix="${1:-rerun_$(date +%Y%m%d_%H%M%S)}"
[[ "$prefix" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
bf="${prefix}_bf16"
fp="${prefix}_fp8"
ep="${prefix}_ablation"
long="${prefix}_long"
for name in "$bf" "$fp" "$ep" "$long"; do
    if [[ -e "results/$name.jsonl" ]]; then
        echo "Already exists: results/$name.jsonl" >&2
        exit 2
    fi
done
bash decode_cpu/build.sh
bash cpu/build.sh
if [[ ! -s results/oracle.pt ]]; then
    CARDS="${CARDS%%,*}" bash run.sh oracle.py
fi
bash run.sh bench.py --out "$bf" --check --lengths 4096 8192 16384 32768 65536 --repeats 3
bash run.sh bench.py --out "$fp" --check --fp8 --lengths 4096 8192 16384 20480 32768 65536 --repeats 3 --mixed --transfer --decode 48
bash run.sh bench.py --out "$ep" --lengths 4096 16384 32768 --modes standard dslp --repeats 3 --mixed --transfer --decode 48 --demo
bash run.sh bench.py --out "$long" --fp8 --mixed --repeats 1 --prefill 24576 --decode 480
"$PYTHON" summarize.py "results/$bf.jsonl" "results/$fp.jsonl" "results/$ep.jsonl" "results/$long.jsonl" --folder "results/$prefix" --plot
"$PYTHON" overlap.py "results/$fp.jsonl" "results/$ep.jsonl" "results/$long.jsonl" --folder "results/$prefix" --plot
