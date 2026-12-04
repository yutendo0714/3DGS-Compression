#!/usr/bin/env bash
# E058 (docs/experiments/E058_quantised_networks.md): O3's 18 development runs continued with E052's A stage as
# gsclab.models.cosa_orbit_qnet (the sent networks quantised: QN8 8-bit, then QN4 4-bit integer weights with fp16 row
# scales, trained with fake quantisation; gsclab.anneal_run --module ... --extra model.network_bits=b: 2,500
# iterations, every learning rate annealed to 1/100, Adam kept, the source's seed, no intermediate evaluation);
# inside an arm, lambda 0.002, 0.008, 0.0006 x counter, kitchen, bonsai x seed 0, 1 (gsclab.analysis.qnet --jobs).
# The trial first (scripts/train/trial_E058.sh, unless it has passed). One job at a time beside the other queues
# (gsclab.gpuroom, checked twice 30 s apart; reserved in logs/gpu_reservations/e058.json; capped with
# GSCLAB_GPU_FRACTION at O3's shares); a job that stops without results is tried once more with 1.5 GB more; the
# decode check runs once, right after a run. Resumable.
#   scripts/train/tmux_run.sh e058 scripts/train/queue_E058.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e058.json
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
analyse() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.qnet > /dev/null < /dev/null || true; }
declare -A GB=([counter]=7.8 [kitchen]=9.0 [bonsai]=9.6)               # O3's shares (E039)
declare -A RETRY_GB=([counter]=9.3 [kitchen]=10.5 [bonsai]=11.1)
declare -A BITS=([QN8]=8 [QN4]=4)
MODULE=gsclab.models.cosa_orbit_qnet

if [[ ! -f outputs/E058/_trial/checked ]]; then
    bash scripts/train/trial_E058.sh < /dev/null || { echo "[$(date -u +%FT%T)] E058: the trial failed: stopping"; exit 1; }
fi
for arm in QN8 QN4; do
    n=0
    mapfile -t JOBLIST < <(.venv/bin/python -m gsclab.analysis.qnet --jobs --arms "${arm}")
    for job in "${JOBLIST[@]}"; do
        read -r _ scene lam seed src out <<< "${job}"
        if [[ -f "${out}/results.json" ]]; then n=$((n + 1)); continue; fi
        for gb in "${GB[$scene]}" "${RETRY_GB[$scene]}"; do
            [[ -f "${out}/results.json" ]] && break
            if [[ -d "${out}" ]]; then        # a run that stopped part way: keep its log, start it again
                mkdir -p logs/failed_runs/E058
                cp "${out}/stdout.log" "logs/failed_runs/E058/$(basename "${out}")_$(date -u +%H%M%S).log" 2>/dev/null
                rm -rf "${out}"
            fi
            reserve "${gb}"
            echo "[$(date -u +%FT%T)] E058 ${arm} ${scene} lambda ${lam} seed ${seed} starts (reserved ${gb} GB)"
            GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.anneal_run "${src}" --exp E058 \
                --output "${out}" --module "${MODULE}" --suffix "_qnet${BITS[$arm]}" \
                --extra "model.network_bits=${BITS[$arm]}" < /dev/null
            release
        done
        if [[ -f "${out}/results.json" ]]; then
            CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}" < /dev/null
            echo "[$(date -u +%FT%T)] E058 ${arm} ${scene} lambda ${lam} seed ${seed} done"
            n=$((n + 1))
        else
            echo "[$(date -u +%FT%T)] E058 ${arm} ${scene} lambda ${lam} seed ${seed} failed twice: skipped"
        fi
        analyse
    done
    echo "[$(date -u +%FT%T)] E058 ${arm} done (${n} runs)"
done
analyse
echo "[$(date -u +%FT%T)] E058 queue done"
