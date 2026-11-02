#!/usr/bin/env bash
# E004 Stage 1: collapse-free QAT on playroom λ=0.004 (docs/experiments/E004_collapse_free_qat.md)
# Waits for E003's last run so that at most two training streams share the GPU.
#   scripts/train/tmux_run.sh e004 scripts/train/queue_E004_stage1.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
until grep -q '"name": "deep_blending/playroom/int_lmb0.004_seed1"' docs/experiments/runs.jsonl; do
    sleep 60
done
JOBS=(.venv/bin/python -m gsclab.jobs cosa --dataset deep_blending --scenes playroom --lambdas 0.004 --exp E004)
F2=(model.latent_context_rounding=true model.observer_log_every=100)
"${JOBS[@]}" --variant xint --suffix _round_seed0 --overrides "${F2[@]}"
"${JOBS[@]}" --variant xint --suffix _round_seed1 --overrides "${F2[@]}" train.seed=1
"${JOBS[@]}" --variant int --suffix _qat5k_seed1 --overrides model.qat_start_iteration=5000 train.seed=1
