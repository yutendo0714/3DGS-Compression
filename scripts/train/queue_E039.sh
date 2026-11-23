#!/usr/bin/env bash
# E039 (docs/experiments/E039_o3_seed_reference.md): O3 (Orbit-T) with seeds 1 and 2 (all of seed 1 first) on the
# theme's development scenes, the noise reference for the pilots' BD-rates and E043's three-seed reading.
# Starts after the E033 queue, then in its turn of configs/gpu_order.txt. One job at a time: each
# starts when its need fits next to the reservations and the GPU's reported use (gsclab.gpuroom, checked twice
# 30 s apart), reserves it in logs/gpu_reservations/e039.json while it runs, and is capped with GSCLAB_GPU_FRACTION.
# Resumable: gsclab.jobs skips finished runs.
#   scripts/train/tmux_run.sh e039 scripts/train/queue_E039.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e039.json
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
trap 'rm -f "${RESERVATION}"' EXIT
until grep -q "E033 queue done" logs/e033.log 2>/dev/null; do sleep 300; done
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
reserve() {
    until room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
declare -A GB=([counter]=7.8 [kitchen]=9.0 [bonsai]=9.6)
for seed in 1 2; do
    for lam in 0.002 0.008 0.0006; do
        for scene in counter kitchen bonsai; do
            out=outputs/E039/mipnerf360/${scene}/orbit_lmb${lam}_rotsteps_seed${seed}
            [[ -f "${out}/results.json" ]] && continue
            reserve "${GB[$scene]}"
            echo "[$(date -u +%FT%T)] E039 O3 seed ${seed} ${scene} lambda ${lam} starts (reserved ${GB[$scene]} GB)"
            GSCLAB_GPU_FRACTION=$(fraction "${GB[$scene]}") .venv/bin/python -m gsclab.jobs cosa --dataset mipnerf360 \
                --scenes "${scene}" --exp E039 --variant orbit --lambdas "${lam}" --suffix "_rotsteps_seed${seed}" \
                --overrides model.orbit_rotation=true model.orbit_channel_steps=true "train.seed=${seed}"
            rm -f "${RESERVATION}"
            CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.o3_seed_reference
        done
    done
done
echo "[$(date -u +%FT%T)] E039 queue done"
