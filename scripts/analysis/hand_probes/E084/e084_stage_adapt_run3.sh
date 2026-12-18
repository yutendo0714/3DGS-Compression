#!/usr/bin/env bash
# E084 hand probe 9, resume after the 12-18 13:23 reboot (its second wrapper's full run, from 12:43:53 with N = 10 by
# the rule, finished dev's first scene and was killed in the second). The smoke test passed at 12:43 and is not run
# again. Starts once the queues alive at the reboot have been restarted (restart_queues_1218.sh: "all restarted"), so
# that each takes its turn first; waits for 3.5 GB of room (gsclab.gpuroom, as a hand probe) and reserves it; runs
# dev's scenes 2-10 (skip=1; every scene starts from fresh copies, so the numbers are those of one uninterrupted run);
# joins the two JSONs (e084_stage_adapt_merge.py); checks all 10 scenes as the second wrapper's full check.
set -uo pipefail
cd /workspace/3DGS-Compression
ROOT=$(pwd)
SP=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
RES=logs/gpu_reservations/e084_stage_adapt.json
RUN=${ROOT}/outputs/E084/phase1/lmb0.0004/M_seed0
REF=${RUN}/results.json
P7=${ROOT}/scripts/analysis/hand_probes/E084/e084_adapt_M_seed0.json
until grep -q "all restarted" "${SP}/restart_queues_1218.log" 2>/dev/null; do sleep 30; done
echo "[$(date -u +%FT%T)] the queues are restarted; waiting for room"
until .venv/bin/python -m gsclab.gpuroom --jobs scripts/train/E032.jobs.jsonl --need 3.5 > /dev/null 2>&1; do sleep 20; done
echo "{\"pid\": $$, \"gb\": 3.5}" > "${RES}"
trap 'rm -f "${RES}"' EXIT
echo "[$(date -u +%FT%T)] room; dev's scenes 2-10 start"
(cd third_party/COSA-GS && PYTHONPATH=${ROOT}/third_party/COSA-GS:${ROOT}/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
    "${ROOT}/.venv/bin/python" "${SP}/e084_stage_adapt_probe.py" 3.5 "${SP}/e084_stage_adapt_M_seed0_rest.json" "${RUN}" \
    10 "${REF}" "${P7}" skip=1 arm=M seed=0 steps=20000 > "${SP}/e084_stage_adapt_M_seed0_rest.log" 2>&1 < /dev/null)
rc=$?
echo "[$(date -u +%FT%T)] the rest exit ${rc}"
[[ ${rc} -eq 0 ]] || exit 1
.venv/bin/python "${SP}/e084_stage_adapt_merge.py" "${SP}/e084_stage_adapt_M_seed0_first.json" \
    "${SP}/e084_stage_adapt_M_seed0_rest.json" "${SP}/e084_stage_adapt_M_seed0_merged.json"
rc=$?
ok=$(.venv/bin/python -c "
import json
d = json.load(open('${SP}/e084_stage_adapt_M_seed0_merged.json'))
c, s, p = d.get('check_vs_e084', {}), d['start_check'], d['check_vs_probe7']
print(len(d['scenes']) == 10 and len(c) == 10 and max(c.values()) < 1e-9 and len(s) == 10
      and all(v < 1e-5 for x in s.values() for v in x.values()) and len(p) == 10 and max(p.values()) < 1e-9)")
echo "[$(date -u +%FT%T)] merge exit ${rc}; full check (10 scenes; FM, M and rows equal E084's evaluation; the copies start as FM's fourth; one copy equals probe 7): ${ok}"
