#!/usr/bin/env bash
# E084 hand probe 7 (descriptive; e084_adapt_probe.py's docstring), second start: the first (e084_adapt_run.sh) was
# stopped 4 s into its smoke test (03:08), to raise the cap from 3.5 to 4 GiB: probe 6's full run ran out of its 3.5
# GiB at 03:07 (preparing a part), E084's evaluation of the same dev scenes peaked at up to 3.03 GiB (under a 4 GB
# cap), and this probe adds the variants' copies and one step's graph per piece (about 0.4 GiB). Starts after probe 6
# (e084_context_run2.sh) has ended; waits for 4 GB of room (gsclab.gpuroom, as a hand probe), reserves it; the
# smoke test (dev's first scene, all its parts) must give E084's FM and M bits and rows (its final dev evaluation, per
# stream) and copies that start as FM's fourth component; then the probe on dev's first N scenes: N = 10, or 5 if the
# smoke test's time projects 10 scenes past 20:00 UTC (hand probes end before e069t's last run, about 22:00; this rule
# was fixed before the smoke test ran).
set -uo pipefail
cd /workspace/3DGS-Compression
ROOT=$(pwd)
SP=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
RES=logs/gpu_reservations/e084_adapt.json
RUN=${ROOT}/outputs/E084/phase1/lmb0.0004/M_seed0
REF=${RUN}/results.json
P6=logs/gpu_reservations/e084_context.json
until [[ -f ${P6} ]] || grep -q "full run exit\|exit [1-9]\|: False" "${SP}/e084_context_run2.log" 2>/dev/null; do
    sleep 60
done
if [[ -f ${P6} ]]; then
    pid=$(.venv/bin/python -c "import json; print(json.load(open('${P6}'))['pid'])")
    while kill -0 "${pid}" 2>/dev/null; do sleep 60; done
fi
while [[ -f ${P6} ]]; do sleep 30; done
echo "[$(date -u +%FT%T)] probe 6 ended; waiting for room"
until .venv/bin/python -m gsclab.gpuroom --jobs scripts/train/E032.jobs.jsonl --need 4 > /dev/null 2>&1; do sleep 20; done
echo "{\"pid\": $$, \"gb\": 4}" > "${RES}"
trap 'rm -f "${RES}"' EXIT
probe() {  # out log dev_scenes
    (cd third_party/COSA-GS && PYTHONPATH=${ROOT}/third_party/COSA-GS:${ROOT}/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
        "${ROOT}/.venv/bin/python" "${SP}/e084_adapt_probe.py" 4 "$1" "${RUN}" "$3" "${REF}" arm=M seed=0 \
        steps=20000 > "$2" 2>&1 < /dev/null)
}
t0=$(date +%s)
echo "[$(date -u +%FT%T)] room; smoke test starts"
probe "${SP}/e084_adapt_smoke.json" "${SP}/e084_adapt_smoke.log" 1
rc=$?
t1=$(date +%s)
echo "[$(date -u +%FT%T)] smoke test exit ${rc} ($((t1 - t0)) s)"
[[ ${rc} -eq 0 ]] || exit 1
ok=$(.venv/bin/python -c "
import json
d = json.load(open('${SP}/e084_adapt_smoke.json'))
c, s = d.get('check_vs_e084', {}), d['start_check']
print(len(c) == 1 and max(c.values()) < 1e-9 and all(v < 1e-5 for x in s.values() for v in x.values()))")
echo "[$(date -u +%FT%T)] smoke check (FM, M and rows equal E084's evaluation; the copies start as FM's fourth): ${ok}"
[[ ${ok} == True ]] || exit 1
# the full run's scenes: the smoke test's seconds scaled by the larger of two ratios (rows, and rows x channels, of all
# three streams; E084's evaluation of dev) of the first 10 scenes to the first scene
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
probe "${SP}/e084_adapt_M_seed0.json" "${SP}/e084_adapt_M_seed0.log" "${N}"
rc=$?
echo "[$(date -u +%FT%T)] full run exit ${rc}"
ok=$(.venv/bin/python -c "
import json
d = json.load(open('${SP}/e084_adapt_M_seed0.json'))
c, s = d.get('check_vs_e084', {}), d['start_check']
print(len(c) == ${N} and max(c.values()) < 1e-9 and all(v < 1e-5 for x in s.values() for v in x.values()))")
echo "[$(date -u +%FT%T)] full check (FM, M and rows equal E084's evaluation in every scene; the copies start as FM's fourth): ${ok}"
