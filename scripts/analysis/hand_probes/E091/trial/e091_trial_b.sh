#!/usr/bin/env bash
# E091's GPU trial, part B (not used for anything): dev's heaviest scene as the decoder would go, with the coder.
set -euo pipefail
cd /workspace/3DGS-Compression
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled PYTHONUNBUFFERED=1
OUT=/workspace/3DGS-Compression/outputs/E091/_trial
export GSCLAB_GPU_FRACTION=0.166 PYTHONPATH=/workspace/3DGS-Compression/src
run() { local out=$1; shift; mkdir -p "$out"; echo "[$(date -u +%FT%T)] $out"; .venv/bin/python -W ignore -m gsclab.fcgs_error_train configs/fcgs/e091.yaml "data.model_path=$out" "rows_dir=$OUT/rows" seed=0 "$@"; }
run "$OUT/scenes" mode=scenes scene_set=dev scene=e4ef095f arms=E.net,V.net,E.att coded=M,E.net,V.net,E.att "checkpoint=$OUT/train/checkpoint.pt"
echo "[$(date -u +%FT%T)] trial part B done"
