#!/usr/bin/env bash
# E018 (Orbit-T + ReCo-T in one float codec on playroom; docs/experiments/E018_orbit_reco.md):
# six runs, seed 0 then seed 1, λ = 0.016, 0.004, 0.001; the note's table is updated after every run.
# Resumable: gsclab.launch skips finished runs.
#   scripts/train/tmux_run.sh e018 scripts/train/queue_E018.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
echo "[$(date -Is)] E018"
JOBS=(.venv/bin/python -m gsclab.jobs cosa --dataset deep_blending --scenes playroom --exp E018 --variant orbit_reco)
BOTH=(model.orbit_rotation=true model.orbit_channel_steps=true "model.reco_blocks=[128,32]" model.reco_channels=4)
for seed in 0 1; do
    for lam in 0.016 0.004 0.001; do
        "${JOBS[@]}" --lambdas "${lam}" --suffix "_rotsteps_regions_seed${seed}" --overrides "${BOTH[@]}" "train.seed=${seed}"
        .venv/bin/python -m gsclab.analysis.orbit_reco
    done
done
