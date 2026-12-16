#!/usr/bin/env bash
# E085's trial steps run by hand in the room the queues leave (3.5 GB cap: stricter than the queue's 4 GB), writing
# outputs/E085/_trial as the queue's step 1 would; the check (scripts/train/e085_trial_check.py) is run afterwards.
set -uo pipefail
cd /workspace/3DGS-Compression
ROOT=$(pwd)
CONFIG=${ROOT}/configs/fcgs/e085.yaml
E084=${ROOT}/outputs/E084/phase1/lmb0.0004
TRIAL=${ROOT}/outputs/E085/_trial
RES=logs/gpu_reservations/e085_trial.json
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
FR=$(awk -v c="${CARD_GB}" 'BEGIN { printf "%.3f", 3.5 / c }')
until .venv/bin/python -m gsclab.gpuroom --jobs scripts/train/E032.jobs.jsonl --need 3.5 > /dev/null 2>&1; do sleep 60; done
echo "{\"pid\": $$, \"gb\": 3.5}" > "${RES}"
trap 'rm -f "${RES}"' EXIT
direct() {
    local out=$1; shift
    mkdir -p "${out}"
    echo "[$(date -u +%FT%T)] ${out##*/} starts"
    GSCLAB_GPU_FRACTION=${FR} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_MODE=disabled \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.capped \
        --gpu-fraction "${FR}" --threads 4 --report-peak gsclab.fcgs_scene_memory "${CONFIG}" \
        "data.model_path=${out}" "$@" < /dev/null
    echo "[$(date -u +%FT%T)] ${out##*/} exit $?"
}
[[ -f "${TRIAL}/eval_M/results.json" ]] || direct "${TRIAL}/eval_M" arm=M seed=0 mode=eval scenes=dev \
    multi_part_only=true max_scenes=1 "checkpoint=${E084}/M_seed0/checkpoint.pt"
[[ -f "${TRIAL}/S/results.json" ]] || direct "${TRIAL}/S" arm=S seed=0 steps=300 dev_every=300 dev_scenes=1 \
    log_every=50 final_eval=false
[[ -f "${TRIAL}/S/results.json" ]] && { [[ -f "${TRIAL}/eval_S/results.json" ]] || direct "${TRIAL}/eval_S" arm=S \
    seed=0 mode=eval scenes=dev multi_part_only=true max_scenes=1 coded=true "checkpoint=${TRIAL}/S/checkpoint.pt"; }
[[ -f "${TRIAL}/S/results.json" ]] && { [[ -f "${TRIAL}/decode_S/results.json" ]] || direct "${TRIAL}/decode_S" \
    arm=S seed=0 mode=decode_check decode_scenes=1 decode_rows=200000 "checkpoint=${TRIAL}/S/checkpoint.pt"; }
echo "[$(date -u +%FT%T)] hand trial steps end"
