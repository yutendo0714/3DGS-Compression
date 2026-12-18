#!/usr/bin/env bash
# E084 hand probe 10 (descriptive; e084_window_adapt_probe.py's docstring). Starts after probe 9 (its resume after the
# 12-18 13:23 reboot, e084_stage_adapt_run3.sh; this wrapper's first start died in the reboot while it waited) has
# ended (its PID from its reservation); waits for 3.5 GB of room (gsclab.gpuroom, as a
# hand probe; 3.5 so that E074 lane c's 5 GB jobs fit beside it) and reserves it. The smoke test (dev's first scene,
# all its parts) must give E084's FM and M bits and rows (its final dev evaluation), W and WP equal to probe 5's (per
# part, stream and stage), Ma1 equal to probe 7's Ma_H_0.0001 (per part, stream and stage), and copies that start as
# FM's fourth component; then the probe on dev's first N scenes: N = 10, or 5 if the smoke test's time projects 10
# scenes past 20:00 UTC (hand probes end before e069t's last run; the rule of probes 7-9, fixed before the smoke test).
set -uo pipefail
cd /workspace/3DGS-Compression
ROOT=$(pwd)
SP=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
RES=logs/gpu_reservations/e084_window_adapt.json
RUN=${ROOT}/outputs/E084/phase1/lmb0.0004/M_seed0
REF=${RUN}/results.json
P5=${ROOT}/scripts/analysis/hand_probes/E084/e084_window_probe_M_seed0.json
P7=${ROOT}/scripts/analysis/hand_probes/E084/e084_adapt_M_seed0.json
P9=logs/gpu_reservations/e084_stage_adapt.json
until [[ -f ${P9} ]] || grep -q "full check\|exit [1-9]\|: False" "${SP}/e084_stage_adapt_run3.log" 2>/dev/null; do
    sleep 60
done
if [[ -f ${P9} ]]; then
    pid=$(.venv/bin/python -c "import json; print(json.load(open('${P9}'))['pid'])")
    while kill -0 "${pid}" 2>/dev/null; do sleep 60; done
fi
while [[ -f ${P9} ]]; do sleep 30; done
echo "[$(date -u +%FT%T)] probe 9 ended; waiting for room"
until .venv/bin/python -m gsclab.gpuroom --jobs scripts/train/E032.jobs.jsonl --need 3.5 > /dev/null 2>&1; do sleep 20; done
echo "{\"pid\": $$, \"gb\": 3.5}" > "${RES}"
trap 'rm -f "${RES}"' EXIT
probe() {  # out log dev_scenes
    (cd third_party/COSA-GS && PYTHONPATH=${ROOT}/third_party/COSA-GS:${ROOT}/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
        "${ROOT}/.venv/bin/python" "${SP}/e084_window_adapt_probe.py" 3.5 "$1" "${RUN}" "$3" "${REF}" "${P5}" "${P7}" \
        arm=M seed=0 steps=20000 > "$2" 2>&1 < /dev/null)
}
check() {  # json scenes -> True / False
    .venv/bin/python -c "
import json
d = json.load(open('$1'))
c, c5, c7, s = d['check_vs_e084'], d['check_vs_probe5'], d['check_vs_probe7'], d['start_check']
print(len(c) == $2 and len(c5) == $2 and len(c7) == $2 and len(s) == $2 and max(c.values()) < 1e-9
      and max(c5.values()) < 1e-9 and max(c7.values()) < 1e-9 and all(v < 1e-5 for x in s.values() for v in x.values()))"
}
t0=$(date +%s)
echo "[$(date -u +%FT%T)] room; smoke test starts"
probe "${SP}/e084_window_adapt_smoke.json" "${SP}/e084_window_adapt_smoke.log" 1
rc=$?
t1=$(date +%s)
echo "[$(date -u +%FT%T)] smoke test exit ${rc} ($((t1 - t0)) s)"
[[ ${rc} -eq 0 ]] || exit 1
ok=$(check "${SP}/e084_window_adapt_smoke.json" 1)
echo "[$(date -u +%FT%T)] smoke check (FM, M and rows equal E084's evaluation; W and WP probe 5's; Ma1 probe 7's; the copies start as FM's fourth): ${ok}"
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
probe "${SP}/e084_window_adapt_M_seed0.json" "${SP}/e084_window_adapt_M_seed0.log" "${N}"
rc=$?
echo "[$(date -u +%FT%T)] full run exit ${rc}"
ok=$(check "${SP}/e084_window_adapt_M_seed0.json" "${N}")
echo "[$(date -u +%FT%T)] full check (FM, M and rows equal E084's evaluation in every scene; W and WP probe 5's; Ma1 probe 7's; the copies start as FM's fourth): ${ok}"
