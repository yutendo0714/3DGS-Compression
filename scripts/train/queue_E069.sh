#!/usr/bin/env bash
# E069 (docs/experiments/E069_fcgs_dictionary.md): DCAE-style dictionary in FCGS's probability model, transform
# fixed. Training only (mode=train: the dev scenes, never a test scene), one job at a time beside the other queues
# (gsclab.gpuroom, 4 GB, checked twice 30 s apart; reserved in logs/gpu_reservations/e069.json; capped with
# GSCLAB_GPU_FRACTION):
#   1. the budget check: FD and FM at lambda 4e-4, seed 0, 80,000 steps;
#   2. F0 (no training: the dev reference) at each lambda; then FR, FM, FD, FDr x lambda x seed 0, 1 at 40,000 steps.
# A job that stops without results is tried once more. The test runs (mode=test) are not here: they start only after
# the note's budget check is written (scripts/train/queue_E069_test.sh).
#   scripts/train/tmux_run.sh e069 scripts/train/queue_E069.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e069.json
CONFIG=${ROOT}/configs/fcgs/e069.yaml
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

job() {  # name, overrides...
    local name=$1; shift
    local out="outputs/E069/${name}"
    for attempt in 1 2; do
        [[ -f "${out}/results.json" ]] && break
        reserve "${NEED}"
        echo "[$(date -u +%FT%T)] E069 ${name} starts (reserved ${NEED} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.launch --exp E069 \
            --name "${name}" --module gsclab.fcgs_train --config "${CONFIG}" --output "${out}" --no-ledger \
            --tags fcgs,dictionary -- "$@" < /dev/null
        release
    done
    if [[ -f "${out}/results.json" ]]; then
        echo "[$(date -u +%FT%T)] E069 ${name} done"
    else
        echo "[$(date -u +%FT%T)] E069 ${name} failed twice: skipped"
    fi
}

for arm in FD FM; do
    job "lmb0.0004/${arm}_seed0_80k" arm=${arm} lam=0.0004 seed=0 steps=80000
done
for lam in 0.0004 0.0001 0.0016; do
    job "lmb${lam}/F0" arm=F0 lam=${lam} seed=0
    for seed in 0 1; do
        for arm in FD FM FDr FR; do
            job "lmb${lam}/${arm}_seed${seed}" arm=${arm} lam=${lam} seed=${seed}
        done
    done
done
echo "[$(date -u +%FT%T)] E069 training done"
