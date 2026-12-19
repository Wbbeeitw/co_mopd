#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source env.local train
export CUDA_VISIBLE_DEVICES="" TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=20 MKL_NUM_THREADS=20 OPENBLAS_NUM_THREADS=2 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
exec nice -n 18 python -u experiments/u64/states.py "$1"
