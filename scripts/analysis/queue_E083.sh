#!/usr/bin/env bash
# E083's descriptive probe (docs/experiments/E083_fcgs_memory_locality.md): where E082's room of the scene's own
# decoded rows comes from: three memories on E082's rows of the 20 dev scenes (G: the 16 nearest earlier rows in 3D;
# SN: the 16 of the 64 nearest in 3D that are nearest by FM's key; SF: the 16 nearest by the key outside those 64),
# each mixed into FM's distribution and fitted as E082's S (gsclab.probes.fcgs_memory_locality; the cache under
# ~/.cache/gsclab/E083, the report outputs/E083/memory_locality.json), then the note's results block
# (gsclab.analysis.fcgs_memory_locality, with E082's report for S and RS). One 4 GB reservation
# (logs/gpu_reservations/e083.json): first the trial (stage 1 on the largest dev scene with the checks against
# E082's cache, stage 2 on made-up data of the full size; nothing kept), then the run (resumable: a stage's finished
# files are kept). A run that stops is tried once more.
#   scripts/train/tmux_run.sh e083 scripts/analysis/queue_E083.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=${ROOT}/logs/gpu_reservations/e083.json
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
        --gpu-fraction "$(fraction "${NEED}")" --threads 4 --report-peak gsclab.probes.fcgs_memory_locality "$@" < /dev/null
}

echo "[$(date -u +%FT%T)] E083 probe waits for room (${NEED} GB)"
if [[ ! -f "${ROOT}/outputs/E083/trial_checked" ]]; then
    reserve "${NEED}"
    echo "[$(date -u +%FT%T)] E083 trial starts"
    probe --trial
    status=$?
    release
    [[ ${status} -eq 0 ]] || { echo "[$(date -u +%FT%T)] E083 trial failed (exit ${status}): stopping"; exit 1; }
    mkdir -p "${ROOT}/outputs/E083" && date -u +%FT%T > "${ROOT}/outputs/E083/trial_checked"
    echo "[$(date -u +%FT%T)] E083 trial passed (stage 1 on the largest dev scene, stage 2 at full size)"
fi
status=1
for attempt in 1 2; do
    [[ -f "${ROOT}/outputs/E083/memory_locality.json" ]] && { status=0; break; }
    reserve "${NEED}"
    echo "[$(date -u +%FT%T)] E083 probe starts (reserved ${NEED} GB, attempt ${attempt})"
    probe
    status=$?
    release
    [[ ${status} -eq 0 ]] && break
    echo "[$(date -u +%FT%T)] E083 probe stopped (exit ${status}, attempt ${attempt})"
done
[[ ${status} -eq 0 ]] || { echo "[$(date -u +%FT%T)] E083 probe failed twice: stopping"; exit 1; }
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_memory_locality
echo "[$(date -u +%FT%T)] E083 probe done"
