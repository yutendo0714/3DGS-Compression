#!/usr/bin/env bash
# E074 phase 2 (docs/experiments/E074_fcgs_geo_context.md, section 第2段), lane d: phase 2's jobs
# (scripts/train/lib_E074_phase2.sh) beside lane c (queue_E074c.sh), once lane c's trial has passed
# (outputs/E074/_trial2/checked; declared idle until then), then the analysis. V* is the argument, checked against
# phase 1's rule as lane c does. Reserved in logs/gpu_reservations/e074d.json.
#   scripts/train/tmux_run.sh e074d scripts/train/queue_E074d.sh G3
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
LANE=d
RESERVATION=logs/gpu_reservations/e074d.json
VSTAR=${1:?"V*: the context arm phase 1's rule chose"}
trap 'rm -f "${RESERVATION}"' EXIT
.venv/bin/python - "${VSTAR}" <<'PY' || { echo "[$(date -u +%FT%T)] E074 phase 2: phase 1's rule does not send ${VSTAR} to phase 2: stopping"; exit 1; }
import sys
from gsclab.analysis.fcgs_geo_context import readings, runs
r = readings(runs())
sys.exit(0 if r and r["phase2"] and r["best"] == sys.argv[1] else 1)
PY
source scripts/train/lib_E074_phase2.sh
echo "[$(date -u +%FT%T)] E074 phase 2 second lane starts (V* = ${VSTAR}, queue e074d)"
told=""
until [[ -f outputs/E074/_trial2/checked ]]; do
    [[ -z ${told} ]] && echo "[$(date -u +%FT%T)] E074 phase 2 second lane waits for lane c's trial" && told=1
    idle
    sleep 600
done
phase2 || { echo "[$(date -u +%FT%T)] E074 phase 2: a job failed twice: stopping (queue e074d)"; exit 1; }
.venv/bin/python -m gsclab.analysis.fcgs_geo_heldout
echo "[$(date -u +%FT%T)] E074 phase 2 done (queue e074d)"
