#!/usr/bin/env bash
# E079's descriptive probe (docs/experiments/E079_fcgs_objective_from_weights.md; E069's first 64 training scenes):
# the gradients of each term of FCGS's objective over the colour transform at the released weights (lambda 1e-4,
# 4e-4, 16e-4; gsclab.probes.fcgs_objective, outputs/E079/objective.json), then the note's results block
# (gsclab.analysis.fcgs_objective). One 8 GB reservation (logs/gpu_reservations/e079.json): first the trial (the
# first scene, then the scene with the most Gaussians of the 64, a692506c58be with 3,654,679 in 4 parts, at full
# size; nothing written), then the run. A run that stops is tried once more.
# 2026-12-15: 10 GB instead of 6. The first trial ran out of 6 GB on the first scene (2,028,106 Gaussians, three
# parts, all on the GPU then; peak 5.82 GiB and a 746 MiB allocation refused in the rate's backward). The probe
# now keeps the parts on the CPU (the passes move what they need, as E080's trainer); the trial reports the peaks.
# 2026-12-16 01:18: 8 GB instead of 10 (the queue stopped while it waited, then started again; the probe and its
# trial do not change). Beside e069t, e074c and e084 (13 GB) only 8.5 GB is free, so a 10 GB claim waited for days
# and held back every queue behind it. With the parts on the CPU the peak should be well below the first trial's
# 6.6 GiB (all three parts on the GPU); the trial, capped at 8 GB at full size, reports it and stops if it does not fit.
#   scripts/train/tmux_run.sh e079 scripts/analysis/queue_E079.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=${ROOT}/logs/gpu_reservations/e079.json
NEED=8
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
        --gpu-fraction "$(fraction "${NEED}")" --threads 4 --report-peak gsclab.probes.fcgs_objective "$@" < /dev/null
}

echo "[$(date -u +%FT%T)] E079 probe waits for room (${NEED} GB)"
if [[ ! -f "${ROOT}/outputs/E079/trial_checked" ]]; then
    reserve "${NEED}"
    echo "[$(date -u +%FT%T)] E079 trial starts"
    first=$(CUDA_VISIBLE_DEVICES= .venv/bin/python -c "from gsclab.probes.fcgs_objective import scenes; print(scenes(1)[0][1][:12])")
    probe --only "${first}" && probe --largest
    status=$?
    release
    [[ ${status} -eq 0 ]] || { echo "[$(date -u +%FT%T)] E079 trial failed (exit ${status}): stopping"; exit 1; }
    mkdir -p "${ROOT}/outputs/E079" && date -u +%FT%T > "${ROOT}/outputs/E079/trial_checked"
    echo "[$(date -u +%FT%T)] E079 trial passed (the first scene and the largest, three lambdas)"
fi
status=1
for attempt in 1 2; do
    [[ -f "${ROOT}/outputs/E079/objective.json" ]] && { status=0; break; }
    reserve "${NEED}"
    echo "[$(date -u +%FT%T)] E079 probe starts (reserved ${NEED} GB, attempt ${attempt})"
    probe --out "${ROOT}/outputs/E079"
    status=$?
    release
    [[ ${status} -eq 0 ]] && break
    echo "[$(date -u +%FT%T)] E079 probe stopped (exit ${status}, attempt ${attempt})"
done
[[ ${status} -eq 0 ]] || { echo "[$(date -u +%FT%T)] E079 probe failed twice: stopping"; exit 1; }
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_objective
echo "[$(date -u +%FT%T)] E079 probe done"
