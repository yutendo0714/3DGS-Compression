#!/usr/bin/env bash
# E003: does COSA-GS's QAT training collapse the anchor latent? (docs/experiments/E003_qat_latent_collapse.md)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=(.venv/bin/python -m gsclab.jobs cosa --variant int --dataset deep_blending --scenes playroom --lambdas 0.004 --exp E003)
"${JOBS[@]}" --suffix _qat5k --overrides model.qat_start_iteration=5000
"${JOBS[@]}" --suffix _seed1 --overrides train.seed=1
