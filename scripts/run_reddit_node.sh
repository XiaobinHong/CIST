#!/usr/bin/env bash
set -euo pipefail
dataset="$1"
gpu="$2"
cd /data/CIST
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python=/data/MMGraphConflict/.venv-motivation/bin/python
"$python" -m cist prepare --dataset "$dataset"
"$python" -m cist tune --dataset "$dataset" --device "cuda:$gpu" \
    --output-root results/function_space_v2 --search-config configs/reddit_node_search.json --seeds 11
for split in 61 62 63; do
    "$python" -m cist evaluate --dataset "$dataset" --device "cuda:$gpu" \
        --output-root results/function_space_v2 --split-seed "$split" --seeds 11 22 33
done
