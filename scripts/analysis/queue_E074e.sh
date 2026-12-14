#!/usr/bin/env bash
# E074 phase 1's description per channel (docs/experiments/E074_fcgs_geo_context.md, 12-14 10:40; not part of its
# rule): gsclab.probes.fcgs_geo_channels on every part of the 20 dev scenes for F0, E069's FM and the six phase-1 arms
# (reports in outputs/E074/explore/channels, skipped when present), then phase 1's results block
# (gsclab.analysis.fcgs_geo_context: the six arms, the rule, the per-channel table). It waits until the six arms'
# runs are all finished (declared idle meanwhile: it waits for E074's runs, not for the GPU), then runs once with a
# 4 GB reservation (logs/gpu_reservations/e074e.json; a dev part's preparation needs about 3 GB, as E069's
# evaluations). A run that stops is tried once more (it resumes at the first subject without a report).
#   scripts/train/tmux_run.sh e074e scripts/analysis/queue_E074e.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=${ROOT}/logs/gpu_reservations/e074e.json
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
finished() {
    local n=0
    for arm in G0 G1 G1e G2 G3 G3e; do
        [[ -f "outputs/E074/explore/lmb0.0004/${arm}_seed0/results.json" ]] && n=$((n + 1))
    done
    echo ${n}
}

told=""
until [[ $(finished) -eq 6 ]]; do
    [[ -z ${told} ]] && echo "[$(date -u +%FT%T)] E074 channel probe waits for the six phase-1 arms ($(finished) done)" && told=1
    .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --idle > /dev/null 2>&1
    sleep 600
done
status=1
for attempt in 1 2; do
    reserve "${NEED}"
    echo "[$(date -u +%FT%T)] E074 channel probe starts (reserved ${NEED} GB, attempt ${attempt})"
    GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.capped \
        --gpu-fraction "$(fraction "${NEED}")" --threads 4 --report-peak gsclab.probes.fcgs_geo_channels < /dev/null
    status=$?
    release
    [[ ${status} -eq 0 ]] && break
    echo "[$(date -u +%FT%T)] E074 channel probe stopped (exit ${status}, attempt ${attempt})"
done
[[ ${status} -eq 0 ]] || { echo "[$(date -u +%FT%T)] E074 channel probe failed twice: stopping"; exit 1; }
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_geo_context
echo "[$(date -u +%FT%T)] E074 channel probe done"
