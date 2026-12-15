#!/usr/bin/env bash
# E081's descriptive probe (docs/experiments/E081_fcgs_knn_memory_room.md): a memory of 96 training scenes' rows
# (kNN-LM's datastore: keys from E069's FM, lambda 4e-4, seed 0) mixed into FM's distribution on the 20 dev scenes,
# against a memory read at random (gsclab.probes.fcgs_knn_room; the rows' cache under ~/.cache/gsclab/E081, the report
# outputs/E081/knn_room.json), then the note's results block (gsclab.analysis.fcgs_knn_room). One 4 GB reservation
# (logs/gpu_reservations/e081.json; E076's same preparation peaked at 2.90 GiB allocated, 3.92 GiB reserved): first
# the trial (stage 1 on the first dev scene and the memory's largest scene, stages 2 and 3 on made-up data of the full
# size; nothing kept), then the run (resumable: a stage's finished files are kept). A run that stops is tried once more.
#   scripts/train/tmux_run.sh e081 scripts/analysis/queue_E081.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=${ROOT}/logs/gpu_reservations/e081.json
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
        --gpu-fraction "$(fraction "${NEED}")" --threads 4 --report-peak gsclab.probes.fcgs_knn_room "$@" < /dev/null
}

echo "[$(date -u +%FT%T)] E081 probe waits for room (${NEED} GB)"
if [[ ! -f "${ROOT}/outputs/E081/trial_checked" ]]; then
    reserve "${NEED}"
    echo "[$(date -u +%FT%T)] E081 trial starts"
    probe --trial
    status=$?
    release
    [[ ${status} -eq 0 ]] || { echo "[$(date -u +%FT%T)] E081 trial failed (exit ${status}): stopping"; exit 1; }
    mkdir -p "${ROOT}/outputs/E081" && date -u +%FT%T > "${ROOT}/outputs/E081/trial_checked"
    echo "[$(date -u +%FT%T)] E081 trial passed (stage 1 on two scenes, stages 2 and 3 at full size)"
fi
status=1
for attempt in 1 2; do
    [[ -f "${ROOT}/outputs/E081/knn_room.json" ]] && { status=0; break; }
    reserve "${NEED}"
    echo "[$(date -u +%FT%T)] E081 probe starts (reserved ${NEED} GB, attempt ${attempt})"
    probe
    status=$?
    release
    [[ ${status} -eq 0 ]] && break
    echo "[$(date -u +%FT%T)] E081 probe stopped (exit ${status}, attempt ${attempt})"
done
[[ ${status} -eq 0 ]] || { echo "[$(date -u +%FT%T)] E081 probe failed twice: stopping"; exit 1; }
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_knn_room
echo "[$(date -u +%FT%T)] E081 probe done"
