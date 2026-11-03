#!/usr/bin/env bash
# E007 (Set-R): intra-anchor offset prediction on the four int runs of E005
# (docs/experiments/E007_set_offset_geometry.md). Starts after the E006 queue so that the
# two probes do not share the GPU. Finished probes are skipped.
#   scripts/train/tmux_run.sh e007 scripts/analysis/queue_E007.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
while pgrep -f "queue_E006.sh" >/dev/null; do sleep 30; done
probe() { [[ -f "outputs/E007/${1#outputs/E00?/}/set_offsets.json" ]] ||
          .venv/bin/python -m gsclab.probes.set_offsets --run "$1"; }
probe outputs/E003/deep_blending/playroom/int_lmb0.004_qat5k
probe outputs/E003/deep_blending/playroom/int_lmb0.004_seed1
probe outputs/E001/deep_blending/drjohnson/int_lmb0.004
probe outputs/E001/mipnerf360/bicycle/int_lmb0.002
