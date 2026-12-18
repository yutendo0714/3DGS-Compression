#!/usr/bin/env bash
# E084 hand probe 6, fourth start (descriptive): the third start's full run (07:04-07:39, 4 GiB cap) completed dev's
# first 5 scenes and ran out of memory preparing part 2 of the sixth (c7984518): the earlier parts' keys and symbols
# were on the GPU twice during the part's preparation. e084_context_probe_v3.py keeps them on the CPU until the part's
# first piece; it runs dev's scenes 6-10 (skip=5; the projections are fitted from the training scenes with a fixed
# generator, so its numbers are those of one run) with a 4 GiB cap, after probe 8 (e084_token_adapt_run.sh) has ended
# (its PID from its reservation); waits for 4 GB of room (gsclab.gpuroom, as a hand probe) and reserves it. Then the
# two JSONs are merged (e084_context_merge.py: the same projections required; FM, M and rows of all 10 scenes checked
# against probe 4).
set -uo pipefail
cd /workspace/3DGS-Compression
ROOT=$(pwd)
SP=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
RES=logs/gpu_reservations/e084_context.json
RUN=${ROOT}/outputs/E084/phase1/lmb0.0004/M_seed0
REF=${SP}/e084_retrieval_probe_M_seed0.json
P8=logs/gpu_reservations/e084_token_adapt.json
until [[ -f ${P8} ]] || grep -q "full check\|exit [1-9]\|: False" "${SP}/e084_token_adapt_run.log" 2>/dev/null; do
    sleep 60
done
if [[ -f ${P8} ]]; then
    pid=$(.venv/bin/python -c "import json; print(json.load(open('${P8}'))['pid'])")
    while kill -0 "${pid}" 2>/dev/null; do sleep 60; done
fi
while [[ -f ${P8} ]]; do sleep 30; done
echo "[$(date -u +%FT%T)] probe 8 ended; waiting for room"
until .venv/bin/python -m gsclab.gpuroom --jobs scripts/train/E032.jobs.jsonl --need 4 > /dev/null 2>&1; do sleep 20; done
echo "{\"pid\": $$, \"gb\": 4}" > "${RES}"
trap 'rm -f "${RES}"' EXIT
echo "[$(date -u +%FT%T)] room; the rest (dev's scenes 6-10) starts"
(cd third_party/COSA-GS && PYTHONPATH=${ROOT}/third_party/COSA-GS:${ROOT}/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
    "${ROOT}/.venv/bin/python" "${SP}/e084_context_probe_v3.py" 4 "${SP}/e084_context_probe_M_seed0_rest.json" "${RUN}" 4 \
    0.02 10 "${REF}" skip=5 arm=M seed=0 steps=20000 > "${SP}/e084_context_probe_M_seed0_rest.log" 2>&1 < /dev/null)
rc=$?
echo "[$(date -u +%FT%T)] the rest exit ${rc}"
[[ ${rc} -eq 0 ]] || exit 1
.venv/bin/python "${SP}/e084_context_merge.py" "${SP}/e084_context_probe_M_seed0.json" \
    "${SP}/e084_context_probe_M_seed0_rest.json" "${REF}" "${SP}/e084_context_probe_M_seed0_merged.json"
rc=$?
ok=$(.venv/bin/python -c "
import json
d = json.load(open('${SP}/e084_context_probe_M_seed0_merged.json'))
print(len(d['scenes']) == 10 and d['check_vs_probe4'] < 1e-9)")
echo "[$(date -u +%FT%T)] merge exit ${rc}; full check (10 scenes; FM, M and rows equal probe 4's): ${ok}"
