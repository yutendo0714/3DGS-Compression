#!/usr/bin/env bash
# E009 (Orbit-A): each anchor's sensitivity-whitened basis on the four int runs of E005
# (docs/experiments/E009_orbit_adaptive_basis.md). Finished probes are skipped.
#   scripts/train/tmux_run.sh e009 scripts/analysis/queue_E009.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
probe() { [[ -f "outputs/E009/${1#outputs/E00?/}/orbit_adaptive.json" ]] ||
          .venv/bin/python -m gsclab.probes.orbit_adaptive --run "$1"; }
probe outputs/E003/deep_blending/playroom/int_lmb0.004_qat5k
probe outputs/E003/deep_blending/playroom/int_lmb0.004_seed1
probe outputs/E001/deep_blending/drjohnson/int_lmb0.004
probe outputs/E001/mipnerf360/bicycle/int_lmb0.002
