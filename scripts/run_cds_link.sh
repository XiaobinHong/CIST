#!/usr/bin/env bash
set -euo pipefail
cd /data/CIST
export CUDA_VISIBLE_DEVICES="${1:-1}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
PYTHON=/data/MMGraphConflict/.venv-motivation/bin/python
OUTPUT=results/cds_link_function_space_v2
COMMON=(--dataset CDs --data-root data --cache-root cache/link-function-space-v2 --output-root "$OUTPUT" --search-config configs/cds_link_search.json --device cuda:0 --threads 4)
"$PYTHON" -m cist.link_cli prepare "${COMMON[@]}" --split-seed 60
if [[ ! -f "$OUTPUT/tuning/CDs/selected.json" ]]; then
  "$PYTHON" -m cist.link_cli tune "${COMMON[@]}" --split-seed 60 --seeds 11
fi
for SPLIT in 61 62 63; do
  "$PYTHON" -m cist.link_cli evaluate "${COMMON[@]}" --split-seed "$SPLIT" --seeds 11 22 33
done
"$PYTHON" -m cist.link_cli summarize --output-root "$OUTPUT"
