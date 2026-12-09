#!/usr/bin/env bash
# E069 (docs/experiments/E069_fcgs_dictionary.md) after the budget check (12-09 09:58): FD at lambda 4e-4, seed 0, had
# 0.646 % fewer dev bits at 80,000 steps than at 40,000 (the pre-registered rule: >= 0.2 % in FD or FM), so every arm
# is trained again at 80,000 steps and the test phase reads those runs (scripts/train/queue_E069t.sh 80k).
#   - F0 (no training: the dev reference) at the lambdas still without one; then FD, FM, FDr, FR x lambda x seed 0, 1
#     at 80,000 steps, in outputs/E069/lmb<l>/<arm>_seed<s>_80k (the budget check's FD and FM at lambda 4e-4, seed 0,
#     have the same settings and count: a job whose results.json exists is skipped).
#   - Training only (mode=train: the dev scenes, never a test scene), one job at a time beside the other queues
#     (gsclab.gpuroom, 4 GB, checked twice 30 s apart; reserved in logs/gpu_reservations/e069k.json; capped with
#     GSCLAB_GPU_FRACTION). configs/gpu_order.txt ranks e069k right after e069.
#   - It asks for no room while E069's 40,000-step queue (scripts/train/queue_E069.sh) still runs: E069's jobs go one
#     at a time. A job that stops without results is tried once more.
#   scripts/train/tmux_run.sh e069k scripts/train/queue_E069k.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e069k.json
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
            --tags fcgs,dictionary,80k -- "$@" < /dev/null
        release
    done
    if [[ -f "${out}/results.json" ]]; then
        echo "[$(date -u +%FT%T)] E069 ${name} done"
    else
        echo "[$(date -u +%FT%T)] E069 ${name} failed twice: skipped"
    fi
}

told=""
while pgrep -f "scripts/train/queue_E069\.sh" > /dev/null; do
    [[ -z ${told} ]] && echo "[$(date -u +%FT%T)] E069 80k waits for the 40,000-step queue to stop" && told=1
    sleep 60
done
echo "[$(date -u +%FT%T)] E069 80k queue starts"
for lam in 0.0004 0.0001 0.0016; do
    job "lmb${lam}/F0" arm=F0 lam=${lam} seed=0
    for seed in 0 1; do
        for arm in FD FM FDr FR; do
            job "lmb${lam}/${arm}_seed${seed}_80k" arm=${arm} lam=${lam} seed=${seed} steps=${STEPS}
        done
    done
done
echo "[$(date -u +%FT%T)] E069 80k training done"
