#!/usr/bin/env bash
# E092's second lane of stage 2 (docs/experiments/E092_fcgs_combined_head.md; the stages: lib_E092_fused.sh): takes the evaluations on heldout100f that queue_E092.sh has not
# taken, when a second room is free. The trainings and the note's block are queue_E092.sh's.
#   scripts/train/tmux_run.sh e092b scripts/train/queue_E092b.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
QUEUE=e092b
source scripts/train/lib_E092_fused.sh
trap 'rm -f "${RESERVATION}"' EXIT
lane
echo "[$(date -u +%FT%T)] E092 second lane done"
