#!/usr/bin/env bash
set -euo pipefail
dataset="$1"
gpu="$2"
cd /data/CIST
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python=/data/MMGraphConflict/.venv-motivation/bin/python
"$python" -m cist.link_cli prepare --dataset "$dataset" --split-seed 60
"$python" -m cist.link_cli tune --dataset "$dataset" --device "cuda:$gpu" --seeds 11
for split in 61 62 63; do
    "$python" -m cist.link_cli evaluate --dataset "$dataset" --device "cuda:$gpu" \
        --split-seed "$split" --seeds 11 22 33
done
