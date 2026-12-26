#!/usr/bin/env bash
# E091's GPU trial, part B2: the new size count (not used for anything): dev's smallest scene (309,030 Gaussians) as the decoder would go, with the coder.
set -euo pipefail
cd /workspace/3DGS-Compression
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled PYTHONUNBUFFERED=1
OUT=/workspace/3DGS-Compression/outputs/E091/_trial
export GSCLAB_GPU_FRACTION=0.104 PYTHONPATH=/workspace/3DGS-Compression/src
rm -rf "$OUT/scene_small_new"; mkdir -p "$OUT/scene_small_new"; echo "[$(date -u +%FT%T)] $OUT/scene_small_new"
.venv/bin/python -W ignore -m gsclab.fcgs_error_train configs/fcgs/e091.yaml "data.model_path=$OUT/scene_small_new" "rows_dir=$OUT/rows" seed=0 \
    mode=scenes scene_set=dev scene=23a1c81013 arms=E.net,V.net,E.att coded=M,E.net,V.net "checkpoint=$OUT/train/checkpoint.pt"
echo "[$(date -u +%FT%T)] trial part B2 done"
