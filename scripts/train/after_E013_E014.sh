#!/usr/bin/env bash
# Keep the GPU busy if nobody is around: once E013 (e013a, e013b) and E014 (e014) have all
# exited, resume the paused baseline reproduction (Phase C of E001; resumable, finished runs
# are skipped). Stop this session (or the baselines one) when the GPU is needed for new work.
#   scripts/train/tmux_run.sh chain scripts/train/after_E013_E014.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
alive() { tmux list-panes -t "$1" -F '#{pane_dead}' 2>/dev/null | grep -q 0; }
while alive e013a || alive e013b || alive e014; do sleep 300; done
echo "[$(date -Is)] E013/E014 done; resuming E001 Phase C"
exec scripts/train/queue_E000_E001_baselines.sh
