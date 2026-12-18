#!/usr/bin/env bash
# E084 hand probe 4, run again (descriptive): the first full run stopped at 15:52 when the GPU's SVD of the datastore's
# keys did not converge; the principal directions now come from the covariance's eigenvectors (float64, CPU). Starts
# after the window module's trial has ended; waits for 3.5 GB of room (gsclab.gpuroom, as a hand probe), reserves it,
# runs the smoke test again (2 training scenes, keep 2 %, dev's first scene), then the probe (24 training scenes' first
# parts, keep 5 %; dev's first 10 scenes).
set -uo pipefail
cd /workspace/3DGS-Compression
ROOT=$(pwd)
SP=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
RES=logs/gpu_reservations/e084_retrieval.json
RUN=${ROOT}/outputs/E084/phase1/lmb0.0004/M_seed0
until grep -q "trial steps end" "${SP}/window_trial_run.log" 2>/dev/null; do sleep 60; done
while [[ -f logs/gpu_reservations/window_trial.json ]]; do sleep 30; done
echo "[$(date -u +%FT%T)] the window trial ended; waiting for room"
until .venv/bin/python -m gsclab.gpuroom --jobs scripts/train/E032.jobs.jsonl --need 3.5 > /dev/null 2>&1; do sleep 20; done
echo "{\"pid\": $$, \"gb\": 3.5}" > "${RES}"
trap 'rm -f "${RES}"' EXIT
probe() {  # out log train dev keep
    (cd third_party/COSA-GS && PYTHONPATH=${ROOT}/third_party/COSA-GS:${ROOT}/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
        "${ROOT}/.venv/bin/python" "${SP}/e084_retrieval_probe.py" 3.5 "$1" "${RUN}" "$3" "$4" "$5" arm=M seed=0 \
        steps=20000 > "$2" 2>&1 < /dev/null)
}
echo "[$(date -u +%FT%T)] room; smoke test starts"
probe "${SP}/e084_retrieval_smoke2.json" "${SP}/e084_retrieval_smoke2.log" 2 1 0.02
rc=$?
echo "[$(date -u +%FT%T)] smoke test exit ${rc}"
[[ ${rc} -eq 0 ]] || exit 1
echo "[$(date -u +%FT%T)] full run starts"
probe "${SP}/e084_retrieval_probe_M_seed0.json" "${SP}/e084_retrieval_probe_M_seed0.log" 24 10 0.05
rc=$?
echo "[$(date -u +%FT%T)] full run exit ${rc}"
