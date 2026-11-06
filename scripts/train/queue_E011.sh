#!/usr/bin/env bash
# E011 (Orbit-T): official float vs per-channel steps vs rotation + steps on playroom,
# λ = 0.004 → 0.016 → 0.001 (docs/experiments/E011_orbit_training.md). The λ=0.004 official
# float point is E001's float_lmb0.004. Resumable: gsclab.launch skips finished runs.
#   scripts/train/tmux_run.sh e011 scripts/train/queue_E011.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=(.venv/bin/python -m gsclab.jobs cosa --dataset deep_blending --scenes playroom --exp E011)
for lam in 0.004 0.016 0.001; do
    [[ "${lam}" == 0.004 ]] || "${JOBS[@]}" --variant float --lambdas "${lam}"
    "${JOBS[@]}" --variant orbit --lambdas "${lam}" --suffix _steps --overrides model.orbit_channel_steps=true
    "${JOBS[@]}" --variant orbit --lambdas "${lam}" --suffix _rotsteps \
        --overrides model.orbit_rotation=true model.orbit_channel_steps=true
done
"${JOBS[@]}" --variant float --lambdas 0.004 --suffix _seed1 --overrides train.seed=1
