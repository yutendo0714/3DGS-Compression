#!/usr/bin/env bash
# E076's descriptive probe (docs/experiments/E076_fcgs_shape_room.md; dev scenes only): how many bits a monotone
# correction of the predicted distribution's shape, learnt on one half of E069's 20 dev scenes, saves on the other
# half, on F0 and E069's FM (lambda 4e-4) (gsclab.probes.fcgs_shape_room: the symbols' ends cached in
# outputs/E076/cache and skipped when present, the reports outputs/E076/<base>.json), then the note's results block
# (gsclab.analysis.fcgs_shape_room). One run with a 4 GB reservation (logs/gpu_reservations/e076.json; a dev part's
# preparation peaked at 2.82 GiB allocated, 3.37 GiB reserved in the trial; the fits at full size at 1.2 GiB); the
# first scene's first part has 1M Gaussians, so the full size is met at once. A run that stops is tried once more.
#   scripts/train/tmux_run.sh e076 scripts/analysis/queue_E076.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=${ROOT}/logs/gpu_reservations/e076.json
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

echo "[$(date -u +%FT%T)] E076 probe waits for room (${NEED} GB)"
status=1
for attempt in 1 2; do
    reserve "${NEED}"
    echo "[$(date -u +%FT%T)] E076 probe starts (reserved ${NEED} GB, attempt ${attempt})"
    GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.capped \
        --gpu-fraction "$(fraction "${NEED}")" --threads 4 --report-peak gsclab.probes.fcgs_shape_room \
        "${ROOT}/outputs/E076" < /dev/null
    status=$?
    release
    [[ ${status} -eq 0 ]] && break
    echo "[$(date -u +%FT%T)] E076 probe stopped (exit ${status}, attempt ${attempt})"
done
[[ ${status} -eq 0 ]] || { echo "[$(date -u +%FT%T)] E076 probe failed twice: stopping"; exit 1; }
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_shape_room
echo "[$(date -u +%FT%T)] E076 probe done"
