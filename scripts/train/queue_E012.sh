#!/usr/bin/env bash
# E012 (Orbit-T replicates): extra seeds of the official float (O0) and rotation + steps (O3)
# on playroom at λ = 0.001, 0.004, 0.016 (docs/experiments/E012_orbit_training_replicates.md).
# Two queues run side by side:  O0 | O3.  Resumable: gsclab.launch skips finished runs.
#   scripts/train/tmux_run.sh e012a scripts/train/queue_E012.sh O0
#   scripts/train/tmux_run.sh e012b scripts/train/queue_E012.sh O3
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=(.venv/bin/python -m gsclab.jobs cosa --dataset deep_blending --scenes playroom --exp E012)
case "${1:-}" in
    O0) for seed in 1 2; do for lam in 0.004 0.016 0.001; do
            [[ "${seed}" == 1 && "${lam}" == 0.004 ]] && continue      # E011 float_lmb0.004_seed1
            "${JOBS[@]}" --variant float --lambdas "${lam}" --suffix "_seed${seed}" --overrides "train.seed=${seed}"
        done; done ;;
    O3) for seed in 1 2; do for lam in 0.004 0.016 0.001; do
            "${JOBS[@]}" --variant orbit --lambdas "${lam}" --suffix "_rotsteps_seed${seed}" \
                --overrides model.orbit_rotation=true model.orbit_channel_steps=true "train.seed=${seed}"
        done; done ;;
    *) echo "usage: $0 O0|O3" >&2; exit 2 ;;
esac
