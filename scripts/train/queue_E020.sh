#!/usr/bin/env bash
# E020 (Orbit-T's learned rotation vs a fixed KLT basis, SHTC-style; docs/experiments/E020_orbit_klt.md):
# six float runs on mipnerf360/room, seed 0 then seed 1, λ = 0.002, 0.008, 0.0006. O0 / O1 / O3 come from E013.
# Resumable: gsclab.launch skips finished runs. The note's tables are refreshed after every run once
# gsclab.analysis.orbit_klt exists.
#   scripts/train/tmux_run.sh e020 scripts/train/queue_E020.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
echo "[$(date -Is)] E020"
for seed in 0 1; do
    for lam in 0.002 0.008 0.0006; do
        .venv/bin/python -m gsclab.jobs cosa --dataset mipnerf360 --scenes room --exp E020 --variant orbit_klt \
            --lambdas "${lam}" --suffix "_kltsteps_seed${seed}" \
            --overrides model.orbit_klt=true model.orbit_channel_steps=true "train.seed=${seed}"
        if [ -f src/gsclab/analysis/orbit_klt.py ]; then .venv/bin/python -m gsclab.analysis.orbit_klt; fi
    done
done
echo "[$(date -Is)] E020 done"
