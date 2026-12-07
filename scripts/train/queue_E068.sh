#!/usr/bin/env bash
# E068 (docs/experiments/E068_final_evaluation.md): the final evaluation's training jobs, in its turn of
# configs/gpu_order.txt (after E051 part b). The trial first (scripts/train/trial_E068.sh, unless it has passed); then
#   1. the A stage (gsclab.anneal_run: 2,500 iterations, every learning rate annealed to 1/100, Adam kept, the source's
#      seed) of every 30,000-iteration run that exists (gsclab.analysis.final_eval --jobs anneal);
#   2. the new 30,000-iteration runs: seed 1 of bicycle, flowers, stump, treehill, train, truck, O3 then O0 per lambda
#      (as E023 and E039: gsclab.jobs cosa, train.seed=1);
#   3. the A stage of those new runs.
# One job at a time beside the other queues (gsclab.gpuroom, checked twice 30 s apart; reserved in
# logs/gpu_reservations/e068.json; capped with GSCLAB_GPU_FRACTION at the scene's share); a job that stops without
# results is tried once more with 1.5 GB more. Every finished run gets decode_check, its output kept in the run as
# decode_check.txt. The containers run in their own probe queue (scripts/analysis/probe_E068.sh, tmux e068p).
# Resumable.
#   scripts/train/tmux_run.sh e068 scripts/train/queue_E068.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e068.json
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
plus() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.1f", a + b }'; }
analyse() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.final_eval > /dev/null < /dev/null || true; }
checked() {  # run dir: decode_check, kept in the run
    { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "$1" < /dev/null; echo "exit=$?"; } > "$1/decode_check.txt" 2>&1
    head -1 "$1/decode_check.txt" | cut -c1-300
}
keep_failed() {  # run dir: a run that stopped part way: keep its log, remove it
    mkdir -p logs/failed_runs/E068
    cp "$1/stdout.log" "logs/failed_runs/E068/$(basename "$1")_$(date -u +%H%M%S).log" 2>/dev/null
    rm -rf "$1"
}

anneal_all() {
    local job dataset scene arm lam seed gb src out
    mapfile -t JOBLIST < <(.venv/bin/python -m gsclab.analysis.final_eval --jobs anneal)
    for job in "${JOBLIST[@]}"; do
        read -r dataset scene arm lam seed gb src out <<< "${job}"
        for need in "${gb}" "$(plus "${gb}" 1.5)"; do
            [[ -f "${out}/results.json" ]] && break
            [[ -d "${out}" ]] && keep_failed "${out}"
            reserve "${need}"
            echo "[$(date -u +%FT%T)] E068 A ${arm} ${dataset}/${scene} lambda ${lam} seed ${seed} starts (reserved ${need} GB)"
            GSCLAB_GPU_FRACTION=$(fraction "${need}") .venv/bin/python -m gsclab.anneal_run "${src}" --exp E068 \
                --output "${out}" < /dev/null
            release
        done
        if [[ -f "${out}/results.json" ]]; then
            checked "${out}"
            echo "[$(date -u +%FT%T)] E068 A ${arm} ${dataset}/${scene} lambda ${lam} seed ${seed} done"
        else
            echo "[$(date -u +%FT%T)] E068 A ${arm} ${dataset}/${scene} lambda ${lam} seed ${seed} failed twice: skipped"
        fi
        analyse
    done
}

if [[ ! -f outputs/E068/_trial/checked ]]; then
    bash scripts/train/trial_E068.sh < /dev/null || { echo "[$(date -u +%FT%T)] E068: the trial failed: stopping"; exit 1; }
fi
anneal_all
mapfile -t TRAINLIST < <(.venv/bin/python -m gsclab.analysis.final_eval --jobs train)
for job in "${TRAINLIST[@]}"; do
    read -r dataset scene arm lam gb out <<< "${job}"
    if [[ ${arm} == O3 ]]; then
        variant=(--variant orbit --suffix _rotsteps_seed1 --overrides model.orbit_rotation=true model.orbit_channel_steps=true train.seed=1)
    else
        variant=(--variant float --suffix _seed1 --overrides train.seed=1)
    fi
    for need in "${gb}" "$(plus "${gb}" 1.5)"; do
        [[ -f "${out}/results.json" ]] && break
        [[ -d "${out}" ]] && keep_failed "${out}"
        reserve "${need}"
        echo "[$(date -u +%FT%T)] E068 30k ${arm} ${dataset}/${scene} lambda ${lam} seed 1 starts (reserved ${need} GB)"
        GSCLAB_GPU_FRACTION=$(fraction "${need}") .venv/bin/python -m gsclab.jobs cosa --dataset "${dataset}" \
            --scenes "${scene}" --exp E068 --lambdas "${lam}" "${variant[@]}" < /dev/null
        release
    done
    if [[ -f "${out}/results.json" ]]; then
        checked "${out}"
        echo "[$(date -u +%FT%T)] E068 30k ${arm} ${dataset}/${scene} lambda ${lam} seed 1 done"
    else
        echo "[$(date -u +%FT%T)] E068 30k ${arm} ${dataset}/${scene} lambda ${lam} seed 1 failed twice: skipped"
    fi
    analyse
done
anneal_all
analyse
echo "[$(date -u +%FT%T)] E068 queue done"
