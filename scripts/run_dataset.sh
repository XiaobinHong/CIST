#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cist_python="${CIST_PYTHON:-python}"
"$cist_python" -m cist evaluate --dataset "$1" --device "cuda:${2:-0}"
