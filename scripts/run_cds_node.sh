#!/usr/bin/env bash
set -euo pipefail
cd /data/CIST
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python=/data/MMGraphConflict/.venv-motivation/bin/python
gpus=("${1:-0}" "${2:-2}" "${3:-3}")
gpu="${gpus[0]}"
output=results/cds_node_function_space_v2
mkdir -p logs
"$python" -m cist prepare --dataset CDs
"$python" -m cist tune --dataset CDs --device "cuda:$gpu" --seeds 11 \
    --output-root "$output" --search-config configs/search.json
splits=(61 62 63)
pids=()
for index in 0 1 2; do
    split="${splits[$index]}"
    "$python" -m cist evaluate --dataset CDs --device "cuda:${gpus[$index]}" \
        --output-root "$output" --split-seed "$split" --seeds 11 22 33 \
        > "logs/CDs_node_split${split}.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if [[ "$failed" != 0 ]]; then
    exit 1
fi
"$python" -m cist summarize --output-root "$output"
"$python" -m cist predict --dataset CDs --device "cuda:$gpu" \
    --run-dir "$output/runs/CDs/split61_seed11"
"$python" scripts/audit_function_space_results.py --output-root "$output" \
    --datasets CDs --report reports/cds_node_function_space_v2_verification.json
