#!/usr/bin/env bash
# E084 hand probe 4, third run (descriptive): the second full run (2026-12-17 23:21 - 12-18 00:39) gave NaN for every
# retrieval mixture, because the datastore's keys were kept in half precision and a key above 65,504 became inf. The
# probe now keeps them in float32, and retrieves under two projections, raw (the design) and rob (without the keys
# whose norm is above 100 x the median; e084_retrieval_probe.py's docstring). Waits for 3.5 GB of room
# (gsclab.gpuroom, as a hand probe), reserves it; the smoke test (2 training scenes at 2 %, dev's first scene) must give
# the second smoke test's FM and M bits and rows, with every mixture finite; then the probe (24 training scenes' first
# parts at 5 %, dev's first 10 scenes), checked the same way against the second full run.
set -uo pipefail
cd /workspace/3DGS-Compression
ROOT=$(pwd)
SP=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
RES=logs/gpu_reservations/e084_retrieval.json
RUN=${ROOT}/outputs/E084/phase1/lmb0.0004/M_seed0
echo "[$(date -u +%FT%T)] waiting for room"
until .venv/bin/python -m gsclab.gpuroom --jobs scripts/train/E032.jobs.jsonl --need 3.5 > /dev/null 2>&1; do sleep 20; done
echo "{\"pid\": $$, \"gb\": 3.5}" > "${RES}"
trap 'rm -f "${RES}"' EXIT
probe() {  # out log train dev keep ref
    (cd third_party/COSA-GS && PYTHONPATH=${ROOT}/third_party/COSA-GS:${ROOT}/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
        "${ROOT}/.venv/bin/python" "${SP}/e084_retrieval_probe.py" 3.5 "$1" "${RUN}" "$3" "$4" "$5" "ref=$6" arm=M \
        seed=0 steps=20000 > "$2" 2>&1 < /dev/null)
}
checked() {  # json: FM, M and rows equal the reference's, every retrieval mixture finite
    .venv/bin/python -c "
import json, math
d = json.load(open('$1'))
ok = d.get('check_vs_ref', 1) < 1e-9 and all(math.isfinite(v) for parts in d['scenes'].values() for p in parts
                                             for rec in p.values() for k, v in rec.items() if k.startswith('R'))
print(ok)"
}
echo "[$(date -u +%FT%T)] room; smoke test starts"
probe "${SP}/e084_retrieval_f32_smoke.json" "${SP}/e084_retrieval_f32_smoke.log" 2 1 0.02 \
    "${SP}/e084_retrieval_smoke2.json"
rc=$?
echo "[$(date -u +%FT%T)] smoke test exit ${rc}"
[[ ${rc} -eq 0 ]] || exit 1
ok=$(checked "${SP}/e084_retrieval_f32_smoke.json")
echo "[$(date -u +%FT%T)] smoke check (FM, M and rows equal the second smoke test's; mixtures finite): ${ok}"
[[ ${ok} == True ]] || exit 1
echo "[$(date -u +%FT%T)] full run starts"
probe "${SP}/e084_retrieval_f32_M_seed0.json" "${SP}/e084_retrieval_f32_M_seed0.log" 24 10 0.05 \
    "${SP}/e084_retrieval_probe_M_seed0.json"
rc=$?
echo "[$(date -u +%FT%T)] full run exit ${rc}"
ok=$(checked "${SP}/e084_retrieval_f32_M_seed0.json")
echo "[$(date -u +%FT%T)] full check (FM, M and rows equal the second full run's; mixtures finite): ${ok}"
