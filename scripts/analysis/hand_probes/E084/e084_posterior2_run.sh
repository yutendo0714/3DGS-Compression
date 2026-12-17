#!/usr/bin/env bash
# E084 hand probe 2 (descriptive): the posterior over the copy source continued (e084_posterior2_probe.py: C at tau
# 0.25 / 0.5 / 0.75, F with FM as a hypothesis at tau 0.25 / 0.5 / 1) on M seed 0's 20,000-step checkpoint.
# Starts after probe 1 has ended and E077's phase-2 trial has run (or E077's queue has stopped), so that the trial's
# 4 GB is not held back by this probe; then waits for 3.5 GB of room (gsclab.gpuroom, as a hand probe), reserves it,
# runs a smoke test (the first dev scene, the first 4,096 rows of each stage of each part), and when the smoke test's
# M bits equal group_bits' and no component differs, every part of the 20 dev scenes.
set -uo pipefail
cd /workspace/3DGS-Compression
ROOT=$(pwd)
SP=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
RES=logs/gpu_reservations/e084_posterior2.json
RUN=${ROOT}/outputs/E084/phase1/lmb0.0004/M_seed0
while [[ -f logs/gpu_reservations/e084_posterior.json ]]; do sleep 60; done
until [[ -f outputs/E077/_trial_phase2/checked ]] || grep -q "E077 phase 2: .*stopping" logs/e077b.log; do sleep 60; done
echo "[$(date -u +%FT%T)] probe 1 ended and E077's trial ran; waiting for room"
until .venv/bin/python -m gsclab.gpuroom --jobs scripts/train/E032.jobs.jsonl --need 3.5 > /dev/null 2>&1; do sleep 20; done
echo "{\"pid\": $$, \"gb\": 3.5}" > "${RES}"
trap 'rm -f "${RES}"' EXIT
echo "[$(date -u +%FT%T)] room; smoke test starts"
probe() {  # out log scenes rows
    (cd third_party/COSA-GS && PYTHONPATH=${ROOT}/third_party/COSA-GS:${ROOT}/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
        "${ROOT}/.venv/bin/python" "${SP}/e084_posterior2_probe.py" 3.5 "$1" "${RUN}" "$3" "$4" arm=M seed=0 \
        steps=20000 > "$2" 2>&1 < /dev/null)
}
probe "${SP}/e084_posterior2_smoke.json" "${SP}/e084_posterior2_smoke.log" 1 4096
echo "[$(date -u +%FT%T)] smoke test exit $?"
ok=$("${ROOT}/.venv/bin/python" - "${SP}/e084_posterior2_smoke.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
worst, mism = 0.0, 0.0
for parts in r["scenes"].values():
    for p in parts:
        for s in ("fea", "feq", "geo"):
            m = sum(st["M"] for st in p[s]); c = sum(st["M_check"] for st in p[s])
            worst = max(worst, abs(m - c) / c)
            mism += sum(st["mismatch"] for st in p[s])
print("yes" if worst < 1e-5 and mism == 0 else "no", worst, mism)
EOF
)
echo "[$(date -u +%FT%T)] smoke check: ${ok}"
[[ ${ok} == yes* ]] || exit 1
echo "[$(date -u +%FT%T)] full run starts"
probe "${SP}/e084_posterior2_probe_M_seed0.json" "${SP}/e084_posterior2_probe_M_seed0.log" 20 0
echo "[$(date -u +%FT%T)] full run exit $?"
