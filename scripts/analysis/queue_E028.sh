#!/usr/bin/env bash
# E028: E027's channel-group AR prior fitted to the coded bits (docs/experiments/E028_orbit_ar_hard.md).
# Population: E013 room O3 (3 rates x seeds 0, 1); descriptive: O0 seed 0. Nothing is rendered or trained; the probe
# runs beside the training queues with its GPU memory capped. Resumable.
#   scripts/train/tmux_run.sh e028 scripts/analysis/queue_E028.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
R=outputs/E013/mipnerf360/room
RUNS=()
for seed in 0 1; do for lam in 0.0006 0.002 0.008; do RUNS+=("${R}/orbit_lmb${lam}_rotsteps_seed${seed}"); done; done
for lam in 0.0006 0.002 0.008; do RUNS+=("${R}/float_lmb${lam}_seed0"); done
for run in "${RUNS[@]}"; do
    [[ -f "outputs/E028/${run#outputs/}/orbit_ar_hard.json" ]] && { echo "[E028] skip ${run}"; continue; }
    nice -n 10 .venv/bin/python -m gsclab.capped --gpu-fraction 0.06 --threads 2 gsclab.probes.orbit_ar_hard "${run}" \
        || echo "[E028] failed: ${run}"
done
echo "E028 done"
