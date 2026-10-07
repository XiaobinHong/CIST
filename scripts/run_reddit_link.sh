#!/usr/bin/env bash
set -euo pipefail
dataset="$1"
gpu="$2"
cd /data/CIST
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python=/data/MMGraphConflict/.venv-motivation/bin/python
params=(--dataset "$dataset" --data-root data_sources/magb
        --cache-root cache/link-function-space-v2 --output-root results/link_function_space_v2
        --search-config configs/reddit_link_search.json --device "cuda:$gpu")
"$python" -m cist.link_cli prepare "${params[@]}" --split-seed 60
"$python" -m cist.link_cli tune "${params[@]}" --seeds 11
for split in 61 62 63; do
    "$python" -m cist.link_cli evaluate "${params[@]}" \
        --split-seed "$split" --seeds 11 22 33
done
"$python" -m cist.link_cli summarize --output-root results/link_function_space_v2
