#!/usr/bin/env bash
# E084 hand probe 6 (descriptive): candidates chosen by FM's representation within the scene's own decoded window,
# against the 3D neighbours, with probe 4's reader. Starts after probe 4's full run has ended; waits for 3.5 GB of
# room (gsclab.gpuroom, as a hand probe), reserves it; the smoke test (projection from 1 training scene at 2 %, dev's
# first scene) must give probe 4's FM and M bits on the same rows; then the probe (projection from 4 training scenes
# at 2 %, dev's first 10 scenes, as probe 4).
set -uo pipefail
cd /workspace/3DGS-Compression
ROOT=$(pwd)
SP=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
RES=logs/gpu_reservations/e084_context.json
RUN=${ROOT}/outputs/E084/phase1/lmb0.0004/M_seed0
REF=${SP}/e084_retrieval_probe_M_seed0.json
until grep -q "full run exit" "${SP}/e084_retrieval_rerun.log" 2>/dev/null; do sleep 60; done
while [[ -f logs/gpu_reservations/e084_retrieval.json ]]; do sleep 30; done
echo "[$(date -u +%FT%T)] probe 4 ended; waiting for room"
until .venv/bin/python -m gsclab.gpuroom --jobs scripts/train/E032.jobs.jsonl --need 3.5 > /dev/null 2>&1; do sleep 20; done
echo "{\"pid\": $$, \"gb\": 3.5}" > "${RES}"
trap 'rm -f "${RES}"' EXIT
probe() {  # out log basis_scenes basis_keep dev_scenes
    (cd third_party/COSA-GS && PYTHONPATH=${ROOT}/third_party/COSA-GS:${ROOT}/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
        "${ROOT}/.venv/bin/python" "${SP}/e084_context_probe.py" 3.5 "$1" "${RUN}" "$3" "$4" "$5" "${REF}" arm=M \
        seed=0 steps=20000 > "$2" 2>&1 < /dev/null)
}
echo "[$(date -u +%FT%T)] room; smoke test starts"
probe "${SP}/e084_context_smoke.json" "${SP}/e084_context_smoke.log" 1 0.02 1
rc=$?
echo "[$(date -u +%FT%T)] smoke test exit ${rc}"
[[ ${rc} -eq 0 ]] || exit 1
ok=$(.venv/bin/python -c "import json; d = json.load(open('${SP}/e084_context_smoke.json')); print(d.get('check_vs_probe4', 1) < 1e-9)")
echo "[$(date -u +%FT%T)] smoke check (FM, M and rows equal probe 4's): ${ok}"
[[ ${ok} == True ]] || exit 1
echo "[$(date -u +%FT%T)] full run starts"
probe "${SP}/e084_context_probe_M_seed0.json" "${SP}/e084_context_probe_M_seed0.log" 4 0.02 10
rc=$?
echo "[$(date -u +%FT%T)] full run exit ${rc}"
