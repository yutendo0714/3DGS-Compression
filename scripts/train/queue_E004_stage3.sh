#!/usr/bin/env bash
# E004 Stage 3: F2 on the Mip-NeRF 360 pilot scenes (docs/experiments/E004_collapse_free_qat.md).
# λ-major (three scenes per λ; mid and end points first). The official int curves are E001's.
# Resumable: gsclab.launch skips finished runs.
#   scripts/train/tmux_run.sh e004s3 scripts/train/queue_E004_stage3.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=(.venv/bin/python -m gsclab.jobs cosa --dataset mipnerf360 --exp E004 --variant xint --suffix _round_seed0
      --overrides model.latent_context_rounding=true model.observer_log_every=100)
for lam in 0.002 0.0006 0.008 0.001 0.004; do
    "${JOBS[@]}" --scenes bicycle garden room --lambdas "${lam}"
done
