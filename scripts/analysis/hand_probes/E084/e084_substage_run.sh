#!/usr/bin/env bash
# E084 hand probe 3 (descriptive): memory inside a stage (e084_substage_probe.py) on M seed 0's 20,000-step
# checkpoint. Starts after probe 2 has ended and E086's trial has run (or E086's queue has stopped), so that the
# trial is not held back; waits for 3.5 GB of room (gsclab.gpuroom, as a hand probe), reserves it, runs the smoke
# test (dev's first scene, every part, variants M and S1: S1 must equal M, and M E084's evaluation), then every part
# of the 20 dev scenes with M, S2 and S4.
set -uo pipefail
cd /workspace/3DGS-Compression
ROOT=$(pwd)
SP=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
RES=logs/gpu_reservations/e084_substage.json
RUN=${ROOT}/outputs/E084/phase1/lmb0.0004/M_seed0
while [[ -f logs/gpu_reservations/e084_posterior2.json ]]; do sleep 60; done
until [[ -f outputs/E086/_trial/checked ]] || grep -q "E086 .*stopping" logs/e086.log 2>/dev/null; do sleep 60; done
echo "[$(date -u +%FT%T)] probe 2 ended and E086's trial ran; waiting for room"
until .venv/bin/python -m gsclab.gpuroom --jobs scripts/train/E032.jobs.jsonl --need 3.5 > /dev/null 2>&1; do sleep 20; done
echo "{\"pid\": $$, \"gb\": 3.5}" > "${RES}"
trap 'rm -f "${RES}"' EXIT
echo "[$(date -u +%FT%T)] room; smoke test starts"
probe() {  # out log scenes variants
    (cd third_party/COSA-GS && PYTHONPATH=${ROOT}/third_party/COSA-GS:${ROOT}/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
        "${ROOT}/.venv/bin/python" "${SP}/e084_substage_probe.py" 3.5 "$1" "${RUN}" "$3" "$4" arm=M seed=0 \
        steps=20000 > "$2" 2>&1 < /dev/null)
}
probe "${SP}/e084_substage_smoke.json" "${SP}/e084_substage_smoke.log" 1 M,S1
echo "[$(date -u +%FT%T)] smoke test exit $?"
ok=$("${ROOT}/.venv/bin/python" - "${SP}/e084_substage_smoke.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
same = all(st["M"] == st["S1"] and st["rows_M"] == st["rows_S1"] for parts in r["scenes"].values() for p in parts
           for s in ("fea", "feq", "geo") for st in p[s])
worst = r.get("check_worst_relative", 1.0)
print("yes" if same and worst < 1e-6 else "no", same, worst)
EOF
)
echo "[$(date -u +%FT%T)] smoke check: ${ok}"
[[ ${ok} == yes* ]] || exit 1
echo "[$(date -u +%FT%T)] full run starts"
probe "${SP}/e084_substage_probe_M_seed0.json" "${SP}/e084_substage_probe_M_seed0.log" 20 M,S2,S4
echo "[$(date -u +%FT%T)] full run exit $?"
