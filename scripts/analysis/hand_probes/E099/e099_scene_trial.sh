#!/usr/bin/env bash
# E099's second stage tried on dev's smallest scene (309,030 Gaussians) with the trial's checkpoint (60 steps): the way of measuring only (its numbers say nothing). The head without FM as it was
# trained, and untaught, learning inside the scene, in fused kernels (gsclab.fcgs_fused by=fcgs_without_fm). After E098, on the card that does nothing else.
#   scripts/train/tmux_run.sh e099trial scripts/analysis/hand_probes/E099/e099_scene_trial.sh
set -uo pipefail
prlimit --pid $$ --core=1:1
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
ROOT=$(pwd)
OUT=outputs/E099/_trial/scene
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4 GSCLAB_RAM_MARGIN=5 GSCLAB_RAM_RANK=1
HEAD=VPADKGL.att+AT-FM
ARMS="${HEAD},${HEAD}@head=1e-3+fresh=1+mean=1+replay=3+geo:head=3e-3"
GSCLAB_GPU_FRACTION=0.167 .venv/bin/python -m gsclab.launch --exp E099 --name _trial/scene --module gsclab.fcgs_fused --config "${ROOT}/configs/fcgs/e099.yaml" --output "${OUT}" --no-ledger \
    --tags "fcgs,memory,without-fm,trial" -- by=fcgs_without_fm mode=scenes scene_set=dev scene=23a1c8101358 seed=0 lam=0.0004 memory=R "arms=${ARMS}" "coded=R,${ARMS}" share=0 \
    "marginals=${ROOT}/outputs/E099/marginals/seed0.pt" "checkpoint=${ROOT}/outputs/E099/_trial/first/checkpoint.pt" < /dev/null
rc=$?                                         # (before the echo: its $(date) would reset it)
echo "[$(date -u +%FT%T)] E099's scene trial: exit ${rc}"
exit "${rc}"
