#!/usr/bin/env bash
# Run a command in a detached tmux session, logging to logs/<session>.log.
#   scripts/train/tmux_run.sh <session> <command> [args...]
# The pane stays open after the command exits (remain-on-exit) so its last
# output can be inspected with `tmux attach -t <session>`.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SESSION="$1"; shift
LOG="${ROOT_DIR}/logs/${SESSION}.log"
mkdir -p "${ROOT_DIR}/logs"

if tmux has-session -t "=${SESSION}" 2>/dev/null; then          # "=": the exact name, not a prefix
    echo "tmux session '${SESSION}' already exists" >&2
    exit 1
fi

printf -v CMD '%q ' "$@"
# The status is read into rc first: a $(date) in the same word resets $?, so before 2026-12-09 every exit line said 0.
tmux new-session -d -s "${SESSION}" -c "${ROOT_DIR}" \
    "set -o pipefail; echo \"[\$(date -Is)] start: ${CMD}\"; ${CMD} 2>&1 | tee -a '${LOG}'; \
     rc=\$?; echo \"[\$(date -Is)] exit=\${rc}\" | tee -a '${LOG}'"
tmux set-option -t "${SESSION}" remain-on-exit on >/dev/null
echo "started tmux session '${SESSION}' (log: logs/${SESSION}.log)"
echo "  attach: tmux attach -t ${SESSION}    tail: tail -f logs/${SESSION}.log"
