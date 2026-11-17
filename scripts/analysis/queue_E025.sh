#!/usr/bin/env bash
# E025: the Lagrangian oracle of per-anchor steps on trained Orbit-T (docs/experiments/E025_reco_lagrangian.md).
# Population: E013 room O3 (3 rates x seeds 0, 1); descriptive: O0 seed 0. Nothing is trained; the probe runs
# beside the training queues with its GPU memory capped. Resumable: runs with outputs/E025/.../step_lagrangian.json
# are skipped.
#   scripts/train/tmux_run.sh e025 scripts/analysis/queue_E025.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
R=outputs/E013/mipnerf360/room
RUNS=()
for seed in 0 1; do for lam in 0.0006 0.002 0.008; do RUNS+=("${R}/orbit_lmb${lam}_rotsteps_seed${seed}"); done; done
for lam in 0.0006 0.002 0.008; do RUNS+=("${R}/float_lmb${lam}_seed0"); done
for run in "${RUNS[@]}"; do
    [[ -f "outputs/E025/${run#outputs/}/step_lagrangian.json" ]] && { echo "[E025] skip ${run}"; continue; }
    nice -n 10 .venv/bin/python -m gsclab.capped --gpu-fraction 0.12 --threads 2 gsclab.probes.step_lagrangian "${run}" \
        || echo "[E025] failed: ${run}"
done
echo "E025 done"
