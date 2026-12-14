#!/usr/bin/env bash
# E074 phase 1's second queue (docs/experiments/E074_fcgs_geo_context.md): the two longest arms, G3e (cc8 + geometry,
# about 8 h) and then G3 (cc3 + geometry), beside queue_E074.sh, which goes G1, G1e, G2 and reaches G3 and G3e last
# (it skips an arm whose results.json exists). The same jobs and settings as queue_E074.sh (the arms' configuration is
# the pre-registered one; only who runs them changes). A run another live launcher holds (its launch.lock names a
# live pid) is left to it. One job at a time beside the other queues (gsclab.gpuroom, 4 GB, checked twice 30 s apart;
# reserved in logs/gpu_reservations/e074b.json; capped with GSCLAB_GPU_FRACTION); a job that stops without results is
# tried once more.
#   scripts/train/tmux_run.sh e074b scripts/train/queue_E074b.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e074b.json
CONFIG=${ROOT}/configs/fcgs/e074.yaml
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
held() {  # out: another live launcher holds the run (its launch.lock names a live pid)
    local pid
    [[ -f "$1/launch.lock" ]] || return 1
    pid=$(cat "$1/launch.lock" 2>/dev/null)
    [[ -n ${pid} ]] && kill -0 "${pid}" 2>/dev/null
}

echo "[$(date -u +%FT%T)] E074 second queue starts (G3e, G3)"
for arm in G3e G3; do
    name="explore/lmb0.0004/${arm}_seed0"
    out="outputs/E074/${name}"
    for attempt in 1 2; do
        [[ -f "${out}/results.json" ]] && break
        held "${out}" && break
        reserve "${NEED}"
        if held "${out}"; then
            release
            break
        fi
        echo "[$(date -u +%FT%T)] E074 ${name} starts (reserved ${NEED} GB, attempt ${attempt}, queue e074b)"
        GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.launch --exp E074 \
            --name "${name}" --module gsclab.fcgs_geo_train --config "${CONFIG}" --output "${out}" --no-ledger \
            --tags fcgs,geo-context,explore -- arm=${arm} lam=0.0004 seed=0 < /dev/null
        release
    done
    if [[ -f "${out}/results.json" ]]; then
        echo "[$(date -u +%FT%T)] E074 ${name} done (queue e074b)"
    elif held "${out}"; then
        echo "[$(date -u +%FT%T)] E074 ${name}: e074 trains it, left to it"
    else
        echo "[$(date -u +%FT%T)] E074 ${name} failed twice: stopping (queue e074b)"
        exit 1
    fi
done
echo "[$(date -u +%FT%T)] E074 second queue done"
