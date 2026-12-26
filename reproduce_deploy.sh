#!/usr/bin/env bash
# Full request replay on two positive physical GPU indices. Each must fit one BF16 model.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=""
export CARDS="${CARDS:-2,3}"
export PYTHON="${PYTHON:-python3}"
prefix="${1:-deploy_$(date +%Y%m%d_%H%M%S)}"
[[ "$prefix" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
logs=results/"$prefix"
mkdir -p results
mkdir "$logs"
bash cpu/build.sh
bench() {
    local kind="$1" run="$2"
    shift 2
    bash run.sh compare_deploy.py --engine "$kind" --out "$prefix/$run" "$@"
    sleep 5
}
bench hybrid deploy_hybrid
bench resident deploy_resident
bench nccl deploy_nccl --reference "$logs/deploy_resident_check.pt"
bench hybrid deploy_original --long 1 --rounds 4
"$PYTHON" deploy_summary.py "$logs"/deploy_{hybrid,resident,nccl,original}.jsonl --out "$logs"
echo "Results in $logs"
