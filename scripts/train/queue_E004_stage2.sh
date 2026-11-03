#!/usr/bin/env bash
# E004 Stage 2: the arm chosen by Stage 1's selection rule on the remaining deep_blending
# points (docs/experiments/E004_collapse_free_qat.md). The λ=0.004 playroom point is the
# Stage 1 seed-0 run (F1: E003 int_lmb0.004_qat5k, F2: E004 xint_lmb0.004_round_seed0).
# Resumable: gsclab.launch skips finished runs.
#   scripts/train/tmux_run.sh e004s2 scripts/train/queue_E004_stage2.sh F1|F2
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
case "${1:-}" in
    F1) ARM=(--variant int --suffix _qat5k --overrides model.qat_start_iteration=5000) ;;
    F2) ARM=(--variant xint --suffix _round_seed0
             --overrides model.latent_context_rounding=true model.observer_log_every=100) ;;
    *) echo "usage: $0 F1|F2" >&2; exit 2 ;;
esac
JOBS=(.venv/bin/python -m gsclab.jobs cosa --dataset deep_blending --exp E004)
"${JOBS[@]}" --scenes drjohnson --lambdas 0.004 "${ARM[@]}"
"${JOBS[@]}" --scenes playroom drjohnson --lambdas 0.001 0.002 0.008 0.016 "${ARM[@]}"
