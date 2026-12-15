#!/usr/bin/env bash
# E082's descriptive probe (docs/experiments/E082_fcgs_self_memory_room.md): a memory of the scene's own rows of
# the earlier coding stages (an LZ-style dictionary built while decoding; keys from E069's FM, lambda 4e-4, seed 0)
# mixed into FM's distribution on E081's rows of the 20 dev scenes, against the same memory read at random
# (gsclab.probes.fcgs_self_memory_room; the rows' cache under ~/.cache/gsclab/E082, the report
# outputs/E082/self_memory_room.json), then the note's results block (gsclab.analysis.fcgs_self_memory_room). One
# 4 GB reservation (logs/gpu_reservations/e082.json): first the trial (stage 1 on the largest dev scene with the key
# check, stage 2 on made-up data of the full size; nothing kept), then the run (resumable: a stage's finished files
# are kept). A run that stops is tried once more.
#   scripts/train/tmux_run.sh e082 scripts/analysis/queue_E082.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=${ROOT}/logs/gpu_reservations/e082.json
NEED=4
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
trap 'rm -f "${RESERVATION}"' EXIT
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
reserve() {
    until room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
probe() {
    GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.capped \
        --gpu-fraction "$(fraction "${NEED}")" --threads 4 --report-peak gsclab.probes.fcgs_self_memory_room "$@" < /dev/null
}

echo "[$(date -u +%FT%T)] E082 probe waits for room (${NEED} GB)"
if [[ ! -f "${ROOT}/outputs/E082/trial_checked" ]]; then
    reserve "${NEED}"
    echo "[$(date -u +%FT%T)] E082 trial starts"
    probe --trial
    status=$?
    release
    [[ ${status} -eq 0 ]] || { echo "[$(date -u +%FT%T)] E082 trial failed (exit ${status}): stopping"; exit 1; }
    mkdir -p "${ROOT}/outputs/E082" && date -u +%FT%T > "${ROOT}/outputs/E082/trial_checked"
    echo "[$(date -u +%FT%T)] E082 trial passed (stage 1 on the largest dev scene, stage 2 at full size)"
fi
status=1
for attempt in 1 2; do
    [[ -f "${ROOT}/outputs/E082/self_memory_room.json" ]] && { status=0; break; }
    reserve "${NEED}"
    echo "[$(date -u +%FT%T)] E082 probe starts (reserved ${NEED} GB, attempt ${attempt})"
    probe
    status=$?
    release
    [[ ${status} -eq 0 ]] && break
    echo "[$(date -u +%FT%T)] E082 probe stopped (exit ${status}, attempt ${attempt})"
done
[[ ${status} -eq 0 ]] || { echo "[$(date -u +%FT%T)] E082 probe failed twice: stopping"; exit 1; }
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_self_memory_room
echo "[$(date -u +%FT%T)] E082 probe done"
