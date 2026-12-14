#!/usr/bin/env bash
# E069's descriptive probe of its dictionary blocks (gsclab.probes.fcgs_dict_usage; docs/experiments/E069_*.md, not
# part of its rules, dev scenes only): per-query entries, usage, knockouts and the table swap for every finished
# 80,000-step FD and FDr run, then the note's description (gsclab.analysis.fcgs_dict_usage). It waits until E069's
# twelve FD and FDr runs at 80,000 steps are all finished (declared idle meanwhile: it waits for E069's runs, not for
# the GPU), then runs once with a 4 GB reservation (logs/gpu_reservations/e069u.json; a dev part's preparation needs
# about 3 GB, as E069's evaluations).
#   scripts/train/tmux_run.sh e069u scripts/analysis/queue_E069u.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=${ROOT}/logs/gpu_reservations/e069u.json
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
    for lam in 0.0001 0.0004 0.0016; do for arm in FD FDr; do for seed in 0 1; do
        [[ -f "outputs/E069/lmb${lam}/${arm}_seed${seed}_80k/results.json" ]] && n=$((n + 1))
    done; done; done
    echo ${n}
}

told=""
until [[ $(finished) -eq 12 ]]; do
    [[ -z ${told} ]] && echo "[$(date -u +%FT%T)] E069 usage probe waits for the twelve FD / FDr runs ($(finished) done)" && told=1
    .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --idle > /dev/null 2>&1
    sleep 600
done
reserve "${NEED}"
echo "[$(date -u +%FT%T)] E069 usage probe starts (reserved ${NEED} GB)"
GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.capped \
    --gpu-fraction "$(fraction "${NEED}")" --threads 4 --report-peak gsclab.probes.fcgs_dict_usage < /dev/null
status=$?
release
[[ ${status} -eq 0 ]] || { echo "[$(date -u +%FT%T)] E069 usage probe failed (exit ${status}): stopping"; exit 1; }
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_dict_usage
echo "[$(date -u +%FT%T)] E069 usage probe done"
