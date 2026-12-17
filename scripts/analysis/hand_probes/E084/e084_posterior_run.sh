#!/usr/bin/env bash
# E084 hand probe (descriptive): the posterior over the copy source (e084_posterior_probe.py) on M seed 0's
# 20,000-step checkpoint. Waits for 3.5 GB of room (gsclab.gpuroom, as a hand probe), reserves it, runs a smoke test
# (the first dev scene, the first 4,096 rows of each stage of each part), and when the smoke test's M bits equal
# group_bits' and no component differs, every part of the 20 dev scenes.
set -uo pipefail
cd /workspace/3DGS-Compression
ROOT=$(pwd)
SP=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
RES=logs/gpu_reservations/e084_posterior.json
RUN=${ROOT}/outputs/E084/phase1/lmb0.0004/M_seed0
until .venv/bin/python -m gsclab.gpuroom --jobs scripts/train/E032.jobs.jsonl --need 3.5 > /dev/null 2>&1; do sleep 20; done
echo "{\"pid\": $$, \"gb\": 3.5}" > "${RES}"
trap 'rm -f "${RES}"' EXIT
echo "[$(date -u +%FT%T)] room; smoke test starts"
probe() {  # out log scenes rows
    (cd third_party/COSA-GS && PYTHONPATH=${ROOT}/third_party/COSA-GS:${ROOT}/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
        "${ROOT}/.venv/bin/python" "${SP}/e084_posterior_probe.py" 3.5 "$1" "${RUN}" "$3" "$4" arm=M seed=0 \
        steps=20000 > "$2" 2>&1 < /dev/null)
}
probe "${SP}/e084_posterior_smoke.json" "${SP}/e084_posterior_smoke.log" 1 4096
echo "[$(date -u +%FT%T)] smoke test exit $?"
ok=$("${ROOT}/.venv/bin/python" - "${SP}/e084_posterior_smoke.json" <<'EOF'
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
probe "${SP}/e084_posterior_probe_M_seed0.json" "${SP}/e084_posterior_probe_M_seed0.log" 20 0
echo "[$(date -u +%FT%T)] full run exit $?"
