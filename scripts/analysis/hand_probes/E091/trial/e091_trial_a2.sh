#!/usr/bin/env bash
# E091's GPU trial, part A again (not used for anything): 60 steps of the six arms with the revised readers, on the same rows.
set -euo pipefail
cd /workspace/3DGS-Compression
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled PYTHONUNBUFFERED=1
OUT=/workspace/3DGS-Compression/outputs/E091/_trial
export GSCLAB_GPU_FRACTION=0.125 PYTHONPATH=/workspace/3DGS-Compression/src
rm -rf "$OUT/train"; mkdir -p "$OUT/train"; echo "[$(date -u +%FT%T)] $OUT/train"
.venv/bin/python -W ignore -m gsclab.fcgs_error_train configs/fcgs/e091.yaml "data.model_path=$OUT/train" "rows_dir=$OUT/rows" seed=0 mode=train \
    steps=60 curve_every=30 log_every=10 train_scenes=2 buffer_scenes=2 refresh_every=10 curve_scenes=1 dev_scenes=1
echo "[$(date -u +%FT%T)] trial part A2 done"
