#!/usr/bin/env bash
# E027: headroom of a channel-group AR prior in Orbit-T's coordinates (docs/experiments/E027_orbit_ar.md).
# Population: E013 room O3 (3 rates x seeds 0, 1); descriptive: O0 seed 0. Nothing is rendered or trained; the probe
# runs beside the training queues with its GPU memory capped. Resumable.
#   scripts/train/tmux_run.sh e027 scripts/analysis/queue_E027.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
R=outputs/E013/mipnerf360/room
RUNS=()
for seed in 0 1; do for lam in 0.0006 0.002 0.008; do RUNS+=("${R}/orbit_lmb${lam}_rotsteps_seed${seed}"); done; done
for lam in 0.0006 0.002 0.008; do RUNS+=("${R}/float_lmb${lam}_seed0"); done
for run in "${RUNS[@]}"; do
    [[ -f "outputs/E027/${run#outputs/}/orbit_ar.json" ]] && { echo "[E027] skip ${run}"; continue; }
    nice -n 10 .venv/bin/python -m gsclab.capped --gpu-fraction 0.06 --threads 2 gsclab.probes.orbit_ar "${run}" \
        || echo "[E027] failed: ${run}"
done
echo "E027 done"
