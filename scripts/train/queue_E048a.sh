#!/usr/bin/env bash
# E048 part a: the trial, then AD (E041's dictionary block shared and unsent; COSA's entropy model trained and sent
# per scene from PD6) and its 18 runs.
#   scripts/train/tmux_run.sh e048a scripts/train/queue_E048a.sh
STEPS=(trial runs:AD)
source "$(dirname "${BASH_SOURCE[0]}")/run_E048.sh"
