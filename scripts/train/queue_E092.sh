#!/usr/bin/env bash
# E092 (docs/experiments/E092_fcgs_combined_head.md): the head that reads the rows decoded before with everything the decoder has,
# over everything decoded before (R), against E084's M, and against itself without one of its parts (the stages: lib_E092.sh).
#   0. the row files (FM is frozen: what it gives for a drawn row is computed once): queue_E092_rows.sh, both memories from one pass;
#   1. the memory's arms trained side by side, dev's drawn rows measured at the end: a guest beside the queues (ops/patient_run_ranked.sh: it starts only if
#      the card itself has room, gives way to a queue whose job ended, and goes on later with the same bits, gsclab.exact_resume);
#   2. beside the trainings, reserving its room as every queue (gsclab.gpuroom): the full head coded and decoded by the whole-file codec, then heldout100f: M's
#      runs need no training, so they go while the heads are trained. queue_E092b.sh is a second lane of this stage.
# Resumable: finished files, trainings and scenes are kept. The note's block at the end.
#   scripts/train/tmux_run.sh e092 scripts/train/queue_E092.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
QUEUE=e092
source scripts/train/lib_E092.sh
trainings &
TRAININGS=$!
trap 'rm -f "${RESERVATION}"; kill "${TRAININGS}" 2>/dev/null' EXIT
.venv/bin/python -m gsclab.dl3dv_gs_heldout_late verify heldout100f || stop "heldout100f's files do not verify"
( lane )                                       # (a failed evaluation does not stop the trainings)
LANE=$?
wait "${TRAININGS}"
[[ ${LANE} -eq 0 ]] || stop "the lane of stage 2 failed"
.venv/bin/python -m gsclab.analysis.fcgs_combined_head
echo "[$(date -u +%FT%T)] E092 done"
