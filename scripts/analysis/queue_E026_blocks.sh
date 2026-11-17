#!/usr/bin/env bash
# E026 addendum (descriptive, after the verdict): larger region blocks (64, 128, 256 voxels of the anchor grid),
# since 32^3 blocks held only 2-3 anchors each. Same runs and probe as queue_E026.sh.
#   scripts/train/tmux_run.sh e026b scripts/analysis/queue_E026_blocks.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
R=outputs/E013/mipnerf360/room
for seed in 0 1; do for lam in 0.0006 0.002 0.008; do
    run="${R}/orbit_lmb${lam}_rotsteps_seed${seed}"
    [[ -f "outputs/E026/${run#outputs/}/step_sources_blocks64-128-256.json" ]] && { echo "[E026b] skip ${run}"; continue; }
    nice -n 10 .venv/bin/python -m gsclab.capped --gpu-fraction 0.09 --threads 2 gsclab.probes.step_sources "${run}" --blocks 64 128 256 \
        || echo "[E026b] failed: ${run}"
done; done
echo "E026b done"
