#!/usr/bin/env bash
# E084 hand probe 9 (descriptive; e084_stage_adapt_probe.py's docstring), second wrapper (12-18 11:40; the first,
# e084_stage_adapt_run.sh, was stopped while it waited for probe 6 and never started the probe). With 3.5 GB instead
# of 4: E074 lane c's next job (VR, lambda 1.6e-3, seed 0) needs 5 GB when its VM run ends (about 14:00), and beside
# e069t (4), e074d (5) and e084 (4) a 4 GB probe would leave it 4.5 GB; with 3.5 it fits. The probe keeps the copies
# on the CPU outside their stream's pass (its docstring). Starts after probe 6's fourth start (e084_context_run4.sh,
# which itself waits for probe 8) has ended (its PID from its reservation); waits for 3.5 GB of room (gsclab.gpuroom,
# as a hand probe) and reserves it. The smoke test (dev's first scene, all its parts) must give
# E084's FM and M bits and rows (its final dev evaluation, per stream), copies that start as FM's fourth component, and
# FMa1 and Ma1 equal to probe 7's FMa_H_0.0001 and Ma_H_0.0001 (the same computation; probe 8 repeated probe 7 bit for
# bit); then the probe on dev's first N scenes: N = 10, or 5 if the smoke test's time projects 10 scenes past 20:00
# UTC (hand probes end before e069t's last run; this rule was fixed before the smoke test ran, as probes 7 and 8's).
set -uo pipefail
cd /workspace/3DGS-Compression
ROOT=$(pwd)
SP=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
RES=logs/gpu_reservations/e084_stage_adapt.json
RUN=${ROOT}/outputs/E084/phase1/lmb0.0004/M_seed0
REF=${RUN}/results.json
P7=${ROOT}/scripts/analysis/hand_probes/E084/e084_adapt_M_seed0.json
P6=logs/gpu_reservations/e084_context.json
until [[ -f ${P6} ]] || grep -q "full check\|exit [1-9]\|: False" "${SP}/e084_context_run4.log" 2>/dev/null; do
    sleep 60
done
if [[ -f ${P6} ]]; then
    pid=$(.venv/bin/python -c "import json; print(json.load(open('${P6}'))['pid'])")
    while kill -0 "${pid}" 2>/dev/null; do sleep 60; done
fi
while [[ -f ${P6} ]]; do sleep 30; done
echo "[$(date -u +%FT%T)] probe 6 ended; waiting for room"
until .venv/bin/python -m gsclab.gpuroom --jobs scripts/train/E032.jobs.jsonl --need 3.5 > /dev/null 2>&1; do sleep 20; done
echo "{\"pid\": $$, \"gb\": 3.5}" > "${RES}"
trap 'rm -f "${RES}"' EXIT
probe() {  # out log dev_scenes
    (cd third_party/COSA-GS && PYTHONPATH=${ROOT}/third_party/COSA-GS:${ROOT}/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
        "${ROOT}/.venv/bin/python" "${SP}/e084_stage_adapt_probe.py" 3.5 "$1" "${RUN}" "$3" "${REF}" "${P7}" arm=M seed=0 \
        steps=20000 > "$2" 2>&1 < /dev/null)
}
t0=$(date +%s)
echo "[$(date -u +%FT%T)] room; smoke test starts"
probe "${SP}/e084_stage_adapt_smoke.json" "${SP}/e084_stage_adapt_smoke.log" 1
rc=$?
t1=$(date +%s)
echo "[$(date -u +%FT%T)] smoke test exit ${rc} ($((t1 - t0)) s)"
[[ ${rc} -eq 0 ]] || exit 1
ok=$(.venv/bin/python -c "
import json
d = json.load(open('${SP}/e084_stage_adapt_smoke.json'))
c, s, p = d.get('check_vs_e084', {}), d['start_check'], d['check_vs_probe7']
print(len(c) == 1 and max(c.values()) < 1e-9 and all(v < 1e-5 for x in s.values() for v in x.values())
      and len(p) == 1 and max(p.values()) < 1e-9)")
echo "[$(date -u +%FT%T)] smoke check (FM, M and rows equal E084's evaluation; the copies start as FM's fourth; one copy equals probe 7): ${ok}"
[[ ${ok} == True ]] || exit 1
N=$(.venv/bin/python - "${t1}" "$((t1 - t0))" "${REF}" <<'PY'
import datetime
import json
import sys

sys.path.insert(0, "/workspace/3DGS-Compression/src")
from gsclab.fcgs_train import scene_id, splits

now, took, ref = int(sys.argv[1]), int(sys.argv[2]), json.load(open(sys.argv[3]))["fcgs"]["dev"]
width = {"fea": 256, "feq": 48, "geo": 8}
ids = [scene_id(p) for p in splits()["dev"][:10]]
rows = [sum(ref[i][s]["rows"] for s in width) for i in ids]
syms = [sum(ref[i][s]["rows"] * width[s] for s in width) for i in ids]
ratio = max(sum(rows) / rows[0], sum(syms) / syms[0])
end = datetime.datetime.fromtimestamp(now + took * ratio, datetime.timezone.utc)
limit = datetime.datetime(2026, 12, 18, 20, 0, tzinfo=datetime.timezone.utc)
print(10 if end <= limit else 5)
print(f"projected end of 10 scenes {end:%Y-%m-%d %H:%M} UTC (ratio {ratio:.2f})", file=sys.stderr)
PY
)
echo "[$(date -u +%FT%T)] full run starts: dev's first ${N} scenes"
probe "${SP}/e084_stage_adapt_M_seed0.json" "${SP}/e084_stage_adapt_M_seed0.log" "${N}"
rc=$?
echo "[$(date -u +%FT%T)] full run exit ${rc}"
ok=$(.venv/bin/python -c "
import json
d = json.load(open('${SP}/e084_stage_adapt_M_seed0.json'))
c, s, p = d.get('check_vs_e084', {}), d['start_check'], d['check_vs_probe7']
print(len(c) == ${N} and max(c.values()) < 1e-9 and all(v < 1e-5 for x in s.values() for v in x.values())
      and len(p) == ${N} and max(p.values()) < 1e-9)")
echo "[$(date -u +%FT%T)] full check (FM, M and rows equal E084's evaluation in every scene; the copies start as FM's fourth; one copy equals probe 7): ${ok}"
