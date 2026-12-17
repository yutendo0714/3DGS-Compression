#!/usr/bin/env bash
# E084 hand probe 5 (descriptive): the decoder's whole window, untrained (e084_window_probe.py) on M seed 0's
# 20,000-step checkpoint. Starts after probe 4 has ended (its wrapper's full run, or a failed smoke test); waits for
# 3.5 GB of room (gsclab.gpuroom, as a hand probe), reserves it, runs the smoke test (dev's first scene, every part:
# M must equal E084's evaluation, S4 probe 3, MS the cross-part probe, MP E086's trial, and on part 0, which has no
# bank, MS must equal M and W S4), then every part of the 20 dev scenes.
set -uo pipefail
cd /workspace/3DGS-Compression
ROOT=$(pwd)
SP=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
RES=logs/gpu_reservations/e084_window.json
RUN=${ROOT}/outputs/E084/phase1/lmb0.0004/M_seed0
until grep -q "full run exit\|smoke test exit [1-9]\|smoke check: no" "${SP}/e084_retrieval_run.log" 2>/dev/null; do
    sleep 60
done
while [[ -f logs/gpu_reservations/e084_retrieval.json ]]; do sleep 30; done
echo "[$(date -u +%FT%T)] probe 4 ended; waiting for room"
until .venv/bin/python -m gsclab.gpuroom --jobs scripts/train/E032.jobs.jsonl --need 3.5 > /dev/null 2>&1; do sleep 20; done
echo "{\"pid\": $$, \"gb\": 3.5}" > "${RES}"
trap 'rm -f "${RES}"' EXIT
echo "[$(date -u +%FT%T)] room; smoke test starts"
probe() {  # out log scenes
    (cd third_party/COSA-GS && PYTHONPATH=${ROOT}/third_party/COSA-GS:${ROOT}/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
        "${ROOT}/.venv/bin/python" "${SP}/e084_window_probe.py" 3.5 "$1" "${RUN}" "$3" arm=M seed=0 \
        steps=20000 > "$2" 2>&1 < /dev/null)
}
probe "${SP}/e084_window_smoke.json" "${SP}/e084_window_smoke.log" 1
echo "[$(date -u +%FT%T)] smoke test exit $?"
ok=$("${ROOT}/.venv/bin/python" - "${SP}/e084_window_smoke.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
part0 = all(st["MS"] == st["M"] and st["W"] == st["S4"] and st["MSP"] == st["MP"] and st["WP"] == st["S4P"]
            for parts in r["scenes"].values() for s in ("fea", "feq", "geo") for st in parts[0][s])
worst = r.get("check_worst_relative", {})
need = {"M", "S4", "MS", "MP"}
good = need <= set(worst) and all(v < 1e-6 for v in worst.values())
print("yes" if part0 and good else "no", part0, worst)
EOF
)
echo "[$(date -u +%FT%T)] smoke check: ${ok}"
[[ ${ok} == yes* ]] || exit 1
echo "[$(date -u +%FT%T)] full run starts"
probe "${SP}/e084_window_probe_M_seed0.json" "${SP}/e084_window_probe_M_seed0.log" 20
echo "[$(date -u +%FT%T)] full run exit $?"
