#!/usr/bin/env bash
# E013 (Orbit-T G3): official float (O0) / per-channel steps (O1) / rotation + steps (O3),
# two seeds, on drjohnson, room and garden (docs/experiments/E013_orbit_g3.md).
# Queue A = drjohnson + room, queue B = garden (so that two garden runs never share the GPU).
# Every queue runs seed 0 completely before seed 1, mid λ first. Resumable.
#   scripts/train/tmux_run.sh e013a scripts/train/queue_E013.sh A
#   scripts/train/tmux_run.sh e013b scripts/train/queue_E013.sh B
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
arms() {   # dataset scene lambda seed
    local jobs=(.venv/bin/python -m gsclab.jobs cosa --dataset "$1" --scenes "$2" --exp E013 --lambdas "$3")
    "${jobs[@]}" --variant float --suffix "_seed$4" --overrides "train.seed=$4"
    "${jobs[@]}" --variant orbit --suffix "_steps_seed$4" --overrides model.orbit_channel_steps=true "train.seed=$4"
    "${jobs[@]}" --variant orbit --suffix "_rotsteps_seed$4" \
        --overrides model.orbit_rotation=true model.orbit_channel_steps=true "train.seed=$4"
}
case "${1:-}" in
    A) for seed in 0 1; do
           for lam in 0.004 0.016 0.001; do arms deep_blending drjohnson "${lam}" "${seed}"; done
           for lam in 0.002 0.008 0.0006; do arms mipnerf360 room "${lam}" "${seed}"; done
       done ;;
    B) for seed in 0 1; do
           for lam in 0.002 0.008 0.0006; do arms mipnerf360 garden "${lam}" "${seed}"; done
       done ;;
    *) echo "usage: $0 A|B" >&2; exit 2 ;;
esac
