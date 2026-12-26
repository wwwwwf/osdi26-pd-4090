#!/usr/bin/env bash
# Only full UUIDs resolved from positive physical nvidia-smi indices reach CUDA.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=""
export CUDA_DEVICE_ORDER=PCI_BUS_ID
declare -a gpu_uuids=()
IFS=, read -ra physical <<< "${CARDS:-2,1}"
for id in "${physical[@]}"; do
    [[ $id =~ ^[1-9][0-9]*$ ]] || { echo "Forbidden GPU index $id" >&2; exit 2; }
    row=$(nvidia-smi -i "$id" --query-gpu=index,uuid,memory.free,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
    IFS=, read -r index uuid free used util <<< "$row"
    [[ "$id" = "$index" && $uuid = GPU-* ]] || exit 2
    [[ " ${gpu_uuids[*]} " != *" $uuid "* ]] || exit 2
    if (( used > 800 || free < 12000 || util > 15 )); then
        echo "GPU $id busy ($used MiB used, $util% util) or insufficient memory" >&2; exit 3
    fi
    gpu_uuids+=("$uuid")
    echo "physical=$id free_MiB=$free" >&2
done
(("${#gpu_uuids[@]}" > 0)) || exit 2
export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${gpu_uuids[*]}")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GOMP_SPINCOUNT=20000
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p results
exec taskset -c "${CORES:-32-63}" "${PYTHON:-python3}" -u "$@"
