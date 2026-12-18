#!/usr/bin/env bash
# E084 hand probe 8 (descriptive; e084_token_adapt_probe.py's docstring). Starts after probe 6's third start
# (e084_context_run3.sh) has ended (its PID from its reservation); waits for 4 GB of room (gsclab.gpuroom, as a hand
# probe) and reserves it. Then, on dev's first scene (all its parts):
#   1. the smoke test (every variant): FM's bits and rows must equal E084's final dev evaluation, the sent token's bits
#      E077's (FMpT seed 0, per stream), and To must start as FM's fourth; FMa_H_0.0001 against probe 7 is recorded
#      (whether the same computation repeats bit for bit), not required;
#   2. two timed passes: FM alone (no variant), and FM with FMa_H_0.0001 alone (the decoder's extra work of one
#      adaptation; the GPU is shared with the training queues, so the times are indicative);
# then the probe on dev's first N scenes: N = 10, or 5 if the smoke test's time projects 10 scenes past 20:00 UTC from
# the full run's start (hand probes end before e069t's last run, about 22:00; this rule was fixed before the smoke
# test ran, as probe 7's).
set -uo pipefail
cd /workspace/3DGS-Compression
ROOT=$(pwd)
SP=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
RES=logs/gpu_reservations/e084_token_adapt.json
RUN=${ROOT}/outputs/E084/phase1/lmb0.0004/M_seed0
REF=${RUN}/results.json
P7=${ROOT}/scripts/analysis/hand_probes/E084/e084_adapt_M_seed0.json
E077=${ROOT}/outputs/E077/explore/lmb0.0004/FMpT_seed0/results.json
P6=logs/gpu_reservations/e084_context.json
until [[ -f ${P6} ]] || grep -q "full check\|exit [1-9]\|: False" "${SP}/e084_context_run3.log" 2>/dev/null; do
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
probe() {  # out log dev_scenes variants
    (cd third_party/COSA-GS && PYTHONPATH=${ROOT}/third_party/COSA-GS:${ROOT}/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
        "${ROOT}/.venv/bin/python" "${SP}/e084_token_adapt_probe.py" 4 "$1" "${RUN}" "$3" "${REF}" "${P7}" "${E077}" \
        "variants=$4" arm=M seed=0 steps=20000 > "$2" 2>&1 < /dev/null)
}
t0=$(date +%s)
echo "[$(date -u +%FT%T)] room; smoke test starts"
probe "${SP}/e084_token_adapt_smoke.json" "${SP}/e084_token_adapt_smoke.log" 1 all
rc=$?
t1=$(date +%s)
smoke=$((t1 - t0))
echo "[$(date -u +%FT%T)] smoke test exit ${rc} (${smoke} s)"
[[ ${rc} -eq 0 ]] || exit 1
ok=$(.venv/bin/python -c "
import json
d = json.load(open('${SP}/e084_token_adapt_smoke.json'))
a, b, s = d['check_vs_e084'], d['check_vs_e077'], d['start_check']
print(len(a) == 1 and max(a.values()) < 1e-9 and len(b) == 1 and max(b.values()) < 1e-6
      and all(v < 1e-5 for x in s.values() for v in x.values()) and len(s) == 1 and len(next(iter(s.values()))) == 3)")
p7=$(.venv/bin/python -c "
import json
print(json.load(open('${SP}/e084_token_adapt_smoke.json'))['check_vs_probe7'])")
echo "[$(date -u +%FT%T)] smoke check (FM and rows equal E084's evaluation; pT equals E077's; To starts as FM's fourth): ${ok}; FMa_H_0.0001 against probe 7 (recorded): ${p7}"
[[ ${ok} == True ]] || exit 1
for v in none FMa_H_0.0001; do
    a=$(date +%s)
    probe "${SP}/e084_token_adapt_time_${v}.json" "${SP}/e084_token_adapt_time_${v}.log" 1 "${v}"
    rc=$?
    echo "[$(date -u +%FT%T)] timed pass (${v}) exit ${rc} ($(($(date +%s) - a)) s)"
done
# the full run's scenes: the smoke test's seconds scaled by the larger of two ratios (rows, and rows x channels, of all
# three streams; E084's evaluation of dev) of the first 10 scenes to the first scene, from now
N=$(.venv/bin/python - "$(date +%s)" "${smoke}" "${REF}" <<'PY'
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
probe "${SP}/e084_token_adapt_M_seed0.json" "${SP}/e084_token_adapt_M_seed0.log" "${N}" all
rc=$?
echo "[$(date -u +%FT%T)] full run exit ${rc}"
ok=$(.venv/bin/python -c "
import json
d = json.load(open('${SP}/e084_token_adapt_M_seed0.json'))
a, b, s = d['check_vs_e084'], d['check_vs_e077'], d['start_check']
print(len(d['scenes']) == ${N} and len(a) == ${N} and max(a.values()) < 1e-9 and len(b) == ${N} and max(b.values()) < 1e-6
      and all(v < 1e-5 for x in s.values() for v in x.values()))")
echo "[$(date -u +%FT%T)] full check (FM and rows equal E084's evaluation, pT E077's, in every scene; To starts as FM's fourth): ${ok}"
