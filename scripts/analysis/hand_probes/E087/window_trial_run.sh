#!/usr/bin/env bash
# The window module's trial by hand (gsclab.fcgs_window_memory; before any note reads it), after E084's hand probe 5:
# 3.5 GB (gsclab.gpuroom as a hand probe; the cap stricter than a queue's 4 GB), outputs/E087/_trial, W&B disabled.
#   W       arm W trained 300 steps at full size (the peak, the time per step, the buffer's parts);
#   eval    dev's first scene (3 parts), coded, E086's plan: W (the trial's head), M (E084's M seed 0, 20,000 steps),
#           MW (the window read by M's head: probe 5's W), S (E085's trial S head: E085's trial eval_S), each also
#           under the posterior (MP: E086's trial);
#   decode  the codec's check on dev's first multi-part scene, its first 2 parts' first 200,000 rows, W with the plan.
set -uo pipefail
cd /workspace/3DGS-Compression
ROOT=$(pwd)
SP=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
CONFIG=${SP}/window_trial.yaml
E084=${ROOT}/outputs/E084/phase1/lmb0.0004
TRIAL=${ROOT}/outputs/E087/_trial
RES=logs/gpu_reservations/window_trial.json
until grep -q "full run exit\|smoke test exit [1-9]\|smoke check: no" "${SP}/e084_window_run.log" 2>/dev/null; do
    sleep 60
done
while [[ -f logs/gpu_reservations/e084_window.json ]]; do sleep 30; done
echo "[$(date -u +%FT%T)] probe 5 ended; waiting for room"
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
FR=$(awk -v c="${CARD_GB}" 'BEGIN { printf "%.3f", 3.5 / c }')
until .venv/bin/python -m gsclab.gpuroom --jobs scripts/train/E032.jobs.jsonl --need 3.5 > /dev/null 2>&1; do sleep 30; done
echo "{\"pid\": $$, \"gb\": 3.5}" > "${RES}"
trap 'rm -f "${RES}"' EXIT
direct() {
    local out=$1; shift
    mkdir -p "${out}"
    echo "[$(date -u +%FT%T)] ${out##*/} starts"
    GSCLAB_GPU_FRACTION=${FR} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_MODE=disabled \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.capped \
        --gpu-fraction "${FR}" --threads 4 --report-peak gsclab.fcgs_window_memory "${CONFIG}" \
        "data.model_path=${out}" "$@" > "${out}/stdout.log" 2>&1 < /dev/null
    echo "[$(date -u +%FT%T)] ${out##*/} exit $?"
}
[[ -f "${TRIAL}/W/results.json" ]] || direct "${TRIAL}/W" arm=W seed=0 steps=300 dev_every=300 dev_scenes=1 \
    log_every=50 final_eval=false
[[ -f "${TRIAL}/W/results.json" ]] && { [[ -f "${TRIAL}/eval/results.json" ]] || direct "${TRIAL}/eval" arm=W \
    seed=0 mode=eval scenes=dev max_scenes=1 coded=true "checkpoint=${TRIAL}/W/checkpoint.pt" \
    "ref_m=${E084}/M_seed0/checkpoint.pt" ref_m_window=true "ref_s=${ROOT}/outputs/E085/_trial/S/checkpoint.pt"; }
[[ -f "${TRIAL}/W/results.json" ]] && { [[ -f "${TRIAL}/decode/results.json" ]] || direct "${TRIAL}/decode" \
    arm=W seed=0 mode=decode_check decode_scenes=1 decode_rows=200000 "checkpoint=${TRIAL}/W/checkpoint.pt"; }
echo "[$(date -u +%FT%T)] trial steps end"
