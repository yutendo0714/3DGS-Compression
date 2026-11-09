#!/usr/bin/env bash
# Run a command once all the given tmux sessions have exited (pane dead or session gone);
# used to keep the GPU busy with paused work when nobody is around.
#   scripts/train/tmux_run.sh chain scripts/train/after_sessions.sh "e013a e013b e014 e015" \
#       scripts/train/queue_E000_E001_baselines.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
sessions=$1; shift
alive() { tmux list-panes -t "$1" -F '#{pane_dead}' 2>/dev/null | grep -q 0; }
while :; do
    busy=""
    for s in ${sessions}; do alive "${s}" && busy="${busy} ${s}"; done
    [ -z "${busy}" ] && break
    sleep 300
done
echo "[$(date -Is)] all of '${sessions}' have exited; running: $*"
exec "$@"
