#!/usr/bin/env bash
# E075's descriptive probe (docs/experiments/E075_fcgs_scene_adaptation_room.md; dev scenes only): how much room for a
# per-scene adjustment (S: per-channel statistics, T: one vector, C: the whole extra component again) remains on top
# of F0 and E069's FM (lambda 4e-4), on the first part of E069's 20 dev scenes (gsclab.probes.fcgs_scene_adapt,
# reports in outputs/E075, skipped when present), then the note's results block (gsclab.analysis.fcgs_scene_adapt).
# One run with a 4 GB reservation (logs/gpu_reservations/e075.json; a dev part's preparation needs about 3 GB, as
# E069's evaluations); the first scene's first part has 1M Gaussians, so the full size is met at once. A run that
# stops is tried once more (it resumes at the first scene without a report).
#   scripts/train/tmux_run.sh e075 scripts/analysis/queue_E075.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=${ROOT}/logs/gpu_reservations/e075.json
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

status=1
for attempt in 1 2; do
    reserve "${NEED}"
    echo "[$(date -u +%FT%T)] E075 probe starts (reserved ${NEED} GB, attempt ${attempt})"
    GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.capped \
        --gpu-fraction "$(fraction "${NEED}")" --threads 4 --report-peak gsclab.probes.fcgs_scene_adapt \
        "${ROOT}/outputs/E075" < /dev/null
    status=$?
    release
    [[ ${status} -eq 0 ]] && break
    echo "[$(date -u +%FT%T)] E075 probe stopped (exit ${status}, attempt ${attempt})"
done
[[ ${status} -eq 0 ]] || { echo "[$(date -u +%FT%T)] E075 probe failed twice: stopping"; exit 1; }
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_scene_adapt
echo "[$(date -u +%FT%T)] E075 probe done"
