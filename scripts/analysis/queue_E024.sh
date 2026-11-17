#!/usr/bin/env bash
# E024: oracle per-anchor step allocation on trained Orbit-T (docs/experiments/E024_reco_oracle.md).
# Population: E013 room O3 (3 rates x seeds 0, 1); descriptive: O0 seed 0. Nothing is trained; the probe runs
# beside the training queues with its GPU memory capped. Resumable: runs with outputs/E024/.../step_oracle.json
# are skipped.
#   scripts/train/tmux_run.sh e024 scripts/analysis/queue_E024.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
R=outputs/E013/mipnerf360/room
RUNS=()
for seed in 0 1; do for lam in 0.0006 0.002 0.008; do RUNS+=("${R}/orbit_lmb${lam}_rotsteps_seed${seed}"); done; done
for lam in 0.0006 0.002 0.008; do RUNS+=("${R}/float_lmb${lam}_seed0"); done
for run in "${RUNS[@]}"; do
    [[ -f "outputs/E024/${run#outputs/}/step_oracle.json" ]] && { echo "[E024] skip ${run}"; continue; }
    nice -n 10 .venv/bin/python -m gsclab.capped --gpu-fraction 0.12 --threads 2 gsclab.probes.step_oracle "${run}" \
        || echo "[E024] failed: ${run}"
done
echo "E024 done"
