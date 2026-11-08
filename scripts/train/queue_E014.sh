#!/usr/bin/env bash
# E014 (Set-T): slot-free Scaffold-GS 15K on playroom, then the codec stage with the slot-free
# renderer (S1) and with the canonical slot order (S2), λ = 0.016, 0.004, 0.001, seeds 0 and 1
# (docs/experiments/E014_set_training.md). The official float arm is E012's.
# Resumable: gsclab.launch skips finished runs.
#   scripts/train/tmux_run.sh e014 scripts/train/queue_E014.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
.venv/bin/python -m gsclab.jobs scaffold --dataset deep_blending --scenes playroom --scaffold set --exp E014
JOBS=(.venv/bin/python -m gsclab.jobs cosa --dataset deep_blending --scenes playroom --exp E014 --variant set --scaffold set)
for seed in 0 1; do
    for lam in 0.016 0.004 0.001; do
        "${JOBS[@]}" --lambdas "${lam}" --suffix "_canonical_seed${seed}" \
            --overrides model.set_renderer=true model.set_canonical_order=true "train.seed=${seed}"
    done
    for lam in 0.016 0.004 0.001; do
        "${JOBS[@]}" --lambdas "${lam}" --suffix "_render_seed${seed}" --overrides model.set_renderer=true "train.seed=${seed}"
    done
done
