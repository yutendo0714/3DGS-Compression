#!/usr/bin/env bash
# E084 hand probe 6, third start (descriptive; e084_context_probe.py unchanged since the second start, whose smoke test
# passed at 02:49 with probe 4's FM and M bits and rows): the second start's full run ran out of its 3.5 GiB cap at
# 03:07 (preparing part 1 of dev's third scene, 2bf69e54; E084's evaluation of the same dev scenes peaked at up to 3.03
# GiB under a 4 GB cap, and this probe also holds the earlier parts' keys of both projections). The full run again
# (projections from 4 training scenes at 2 %, dev's first 10 scenes) with a 4 GiB cap, after probe 7
# (e084_adapt_run2.sh) has ended (its PID from its reservation); waits for 4 GB of room (gsclab.gpuroom, as a hand
# probe) and reserves it. The second start's partial files are kept as e084_context_*_oom.*.
set -uo pipefail
cd /workspace/3DGS-Compression
ROOT=$(pwd)
SP=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
RES=logs/gpu_reservations/e084_context.json
RUN=${ROOT}/outputs/E084/phase1/lmb0.0004/M_seed0
REF=${SP}/e084_retrieval_probe_M_seed0.json
P7=logs/gpu_reservations/e084_adapt.json
until [[ -f ${P7} ]] || grep -q "full check\|exit [1-9]\|: False" "${SP}/e084_adapt_run2.log" 2>/dev/null; do
    sleep 60
done
if [[ -f ${P7} ]]; then
    pid=$(.venv/bin/python -c "import json; print(json.load(open('${P7}'))['pid'])")
    while kill -0 "${pid}" 2>/dev/null; do sleep 60; done
fi
while [[ -f ${P7} ]]; do sleep 30; done
echo "[$(date -u +%FT%T)] probe 7 ended; waiting for room"
until .venv/bin/python -m gsclab.gpuroom --jobs scripts/train/E032.jobs.jsonl --need 4 > /dev/null 2>&1; do sleep 20; done
echo "{\"pid\": $$, \"gb\": 4}" > "${RES}"
trap 'rm -f "${RES}"' EXIT
echo "[$(date -u +%FT%T)] room; full run starts"
(cd third_party/COSA-GS && PYTHONPATH=${ROOT}/third_party/COSA-GS:${ROOT}/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
    "${ROOT}/.venv/bin/python" "${SP}/e084_context_probe.py" 4 "${SP}/e084_context_probe_M_seed0.json" "${RUN}" 4 0.02 \
    10 "${REF}" arm=M seed=0 steps=20000 > "${SP}/e084_context_probe_M_seed0.log" 2>&1 < /dev/null)
rc=$?
echo "[$(date -u +%FT%T)] full run exit ${rc}"
ok=$(.venv/bin/python -c "import json; d = json.load(open('${SP}/e084_context_probe_M_seed0.json')); print(len(d['scenes']) == 10 and d.get('check_vs_probe4', 1) < 1e-9)")
echo "[$(date -u +%FT%T)] full check (10 scenes; FM, M and rows equal probe 4's): ${ok}"
