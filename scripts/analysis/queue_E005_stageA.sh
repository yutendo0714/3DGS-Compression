#!/usr/bin/env bash
# E005 Stage A: encode-time step scaling on the four int runs whose latent is not collapsed
# at the end (docs/experiments/E005_encode_time_steps.md). The bicycle probe waits for that
# run's Pilot 0 so that the two probes do not share the GPU.
#   scripts/train/tmux_run.sh e005 scripts/analysis/queue_E005_stageA.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
probe() { [[ -f "outputs/E005/${1#outputs/E00?/}/encode_steps.json" ]] ||
          .venv/bin/python -m gsclab.probes.encode_steps --run "$1"; }
probe outputs/E003/deep_blending/playroom/int_lmb0.004_qat5k
probe outputs/E003/deep_blending/playroom/int_lmb0.004_seed1
probe outputs/E001/deep_blending/drjohnson/int_lmb0.004
pilot=outputs/E002/mipnerf360/bicycle/int_lmb0.002/pilot0.json
until [[ -f "${pilot}" || -f "${pilot}.failed" ]]; do sleep 60; done
probe outputs/E001/mipnerf360/bicycle/int_lmb0.002
