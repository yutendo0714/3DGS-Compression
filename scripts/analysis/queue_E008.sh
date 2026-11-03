#!/usr/bin/env bash
# E008 (ReCo-R) Stage A: shared structure in the latent, offset and Gaussian-scaling streams
# on the four int runs of E005 (docs/experiments/E008_reco_attributes.md). Starts after the
# E006/E007 queues so that the probes do not share the GPU. Finished probes are skipped.
#   scripts/train/tmux_run.sh e008 scripts/analysis/queue_E008.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
while pgrep -f "queue_E00[67].sh" >/dev/null; do sleep 30; done
probe() { [[ -f "outputs/E008/${1#outputs/E00?/}/reco_attributes.json" ]] ||
          .venv/bin/python -m gsclab.probes.reco_attributes --run "$1"; }
probe outputs/E003/deep_blending/playroom/int_lmb0.004_qat5k
probe outputs/E003/deep_blending/playroom/int_lmb0.004_seed1
probe outputs/E001/deep_blending/drjohnson/int_lmb0.004
probe outputs/E001/mipnerf360/bicycle/int_lmb0.002
