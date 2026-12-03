#!/usr/bin/env bash
# E053 (docs/experiments/E053_anneal_all_arms.md): every new-theme arm's development runs continued with E052's A stage
# (gsclab.anneal_run: 2,500 iterations, every learning rate annealed to 1/100, Adam kept, the source's seed, no
# intermediate evaluation), arm by arm in the order O3, P, PD, GM, GD, GDN, G, OD, O0; inside an arm, lambda 0.002,
# 0.008, 0.0006 x counter, kitchen, bonsai x seed 0, 1 (gsclab.analysis.anneal_all --jobs; a source not finished yet
# is left out). The trial first (scripts/train/trial_E053.sh, unless it has passed). One job at a time beside the
# other queues (gsclab.gpuroom, checked twice 30 s apart; reserved in logs/gpu_reservations/e053.json; capped with
# GSCLAB_GPU_FRACTION at O3's shares); a job that stops without results is tried once more with 1.5 GB more.
# Resumable.
#   scripts/train/tmux_run.sh e053 scripts/train/queue_E053.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e053.json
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
analyse() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.anneal_all > /dev/null < /dev/null || true; }
declare -A GB=([counter]=7.8 [kitchen]=9.0 [bonsai]=9.6)               # O3's shares (E039)
declare -A RETRY_GB=([counter]=9.3 [kitchen]=10.5 [bonsai]=11.1)
ARMS=(O3 P PD GM GD GDN G OD O0)

if [[ ! -f outputs/E053/_trial/checked ]]; then
    bash scripts/train/trial_E053.sh < /dev/null || { echo "[$(date -u +%FT%T)] E053: the trial failed: stopping"; exit 1; }
fi
for arm in "${ARMS[@]}"; do
    n=0
    mapfile -t JOBLIST < <(.venv/bin/python -m gsclab.analysis.anneal_all --jobs --arms "${arm}")
    for job in "${JOBLIST[@]}"; do
        read -r _ scene lam seed src out <<< "${job}"
        for gb in "${GB[$scene]}" "${RETRY_GB[$scene]}"; do
            [[ -f "${out}/results.json" ]] && break
            if [[ -d "${out}" ]]; then        # a run that stopped part way: keep its log, start it again
                mkdir -p logs/failed_runs/E053
                cp "${out}/stdout.log" "logs/failed_runs/E053/$(basename "${out}")_$(date -u +%H%M%S).log" 2>/dev/null
                rm -rf "${out}"
            fi
            reserve "${gb}"
            echo "[$(date -u +%FT%T)] E053 ${arm} ${scene} lambda ${lam} seed ${seed} starts (reserved ${gb} GB)"
            GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.anneal_run "${src}" --exp E053 \
                --output "${out}" < /dev/null
            release
        done
        if [[ -f "${out}/results.json" ]]; then
            CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}" < /dev/null
            n=$((n + 1))
        else
            echo "[$(date -u +%FT%T)] E053 ${arm} ${scene} lambda ${lam} seed ${seed} failed twice: skipped"
        fi
        analyse
    done
    echo "[$(date -u +%FT%T)] E053 ${arm} done (${n} runs)"
done
analyse
echo "[$(date -u +%FT%T)] E053 queue done"
