#!/usr/bin/env bash
# E069 (docs/experiments/E069_fcgs_dictionary.md), a second 80,000-step queue beside queue_E069k.sh (12-11): the same
# jobs (the same names, settings, outputs and 4 GB cap) taken from the other end of e069k's list, so that the two
# queues meet in the middle and E069's remaining runs train two at a time. Nothing about a run changes.
#   - Why: FCGS's training is bound by its Python main thread (about 1.4 CPU cores; 0-3 % of the GPU when alone), and
#     it slows 2-3x when a COSA run shares the card. Two FCGS runs side by side cost 4 GB more of the card and little
#     of each other's speed; the 18 remaining runs (one at a time 7-15 h each) take about half the days.
#   - A job whose results.json exists is skipped. A job another live launcher holds (launch.lock with a live pid:
#     e069k trains it) is left to it. gsclab.launch also skips a locked run by itself (it returns without results,
#     which e069k then logs as "failed twice: skipped" for that run while this queue trains it).
#   - Training only (mode=train: the dev scenes, never a test scene), one job at a time (gsclab.gpuroom, 4 GB, checked
#     twice 30 s apart; reserved in logs/gpu_reservations/e069p.json; capped with GSCLAB_GPU_FRACTION).
#     configs/gpu_order.txt ranks e069p right after e069k.
#   scripts/train/tmux_run.sh e069p scripts/train/queue_E069p.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e069p.json
CONFIG=${ROOT}/configs/fcgs/e069.yaml
NEED=4
STEPS=80000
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
held() {  # out: another live launcher holds the run (its launch.lock names a live pid)
    local pid
    [[ -f "$1/launch.lock" ]] || return 1
    pid=$(cat "$1/launch.lock" 2>/dev/null)
    [[ -n ${pid} ]] && kill -0 "${pid}" 2>/dev/null
}

job() {  # name, overrides...
    local name=$1; shift
    local out="outputs/E069/${name}"
    for attempt in 1 2; do
        [[ -f "${out}/results.json" ]] && break
        if held "${out}"; then
            echo "[$(date -u +%FT%T)] E069 ${name}: e069k trains it, left to it"
            return 0
        fi
        reserve "${NEED}"
        if held "${out}"; then
            release
            echo "[$(date -u +%FT%T)] E069 ${name}: e069k trains it, left to it"
            return 0
        fi
        echo "[$(date -u +%FT%T)] E069 ${name} starts (reserved ${NEED} GB, attempt ${attempt}, queue e069p)"
        GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.launch --exp E069 \
            --name "${name}" --module gsclab.fcgs_train --config "${CONFIG}" --output "${out}" --no-ledger \
            --tags fcgs,dictionary,80k -- "$@" < /dev/null
        release
    done
    if [[ -f "${out}/results.json" ]]; then
        echo "[$(date -u +%FT%T)] E069 ${name} done (queue e069p)"
    elif held "${out}"; then
        echo "[$(date -u +%FT%T)] E069 ${name}: e069k trains it, left to it"
    else
        echo "[$(date -u +%FT%T)] E069 ${name} failed twice: skipped (queue e069p)"
    fi
}

echo "[$(date -u +%FT%T)] E069 80k second queue starts (e069k's jobs from the other end)"
for lam in 0.0016 0.0001 0.0004; do
    for seed in 1 0; do
        for arm in FR FDr FM FD; do
            job "lmb${lam}/${arm}_seed${seed}_80k" arm=${arm} lam=${lam} seed=${seed} steps=${STEPS}
        done
    done
    job "lmb${lam}/F0" arm=F0 lam=${lam} seed=0
done
echo "[$(date -u +%FT%T)] E069 80k second queue done"
