#!/usr/bin/env bash
# E006 (Orbit-R): sensitivity-aligned rotation on the four int runs of E005
# (docs/experiments/E006_orbit_sensitivity_rotation.md). Finished probes are skipped.
#   scripts/train/tmux_run.sh e006 scripts/analysis/queue_E006.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
probe() { [[ -f "outputs/E006/${1#outputs/E00?/}/orbit_rotation.json" ]] ||
          .venv/bin/python -m gsclab.probes.orbit_rotation --run "$1"; }
probe outputs/E003/deep_blending/playroom/int_lmb0.004_qat5k
probe outputs/E003/deep_blending/playroom/int_lmb0.004_seed1
probe outputs/E001/deep_blending/drjohnson/int_lmb0.004
probe outputs/E001/mipnerf360/bicycle/int_lmb0.002
