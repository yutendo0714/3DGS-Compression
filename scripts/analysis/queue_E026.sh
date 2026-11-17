#!/usr/bin/env bash
# E026: sources of the oracle gain and what a decoder could realise (docs/experiments/E026_reco_sources.md).
# Population: E013 room O3 (3 rates x seeds 0, 1). Nothing is trained; the probe runs
# beside the training queues with its GPU memory capped. Resumable: runs with outputs/E026/.../step_sources.json
# are skipped.
#   scripts/train/tmux_run.sh e026 scripts/analysis/queue_E026.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
R=outputs/E013/mipnerf360/room
RUNS=()
for seed in 0 1; do for lam in 0.0006 0.002 0.008; do RUNS+=("${R}/orbit_lmb${lam}_rotsteps_seed${seed}"); done; done
for run in "${RUNS[@]}"; do
    [[ -f "outputs/E026/${run#outputs/}/step_sources.json" ]] && { echo "[E026] skip ${run}"; continue; }
    nice -n 10 .venv/bin/python -m gsclab.capped --gpu-fraction 0.12 --threads 2 gsclab.probes.step_sources "${run}" \
        || echo "[E026] failed: ${run}"
done
echo "E026 done"
