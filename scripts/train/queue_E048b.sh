#!/usr/bin/env bash
# E048 part b: once the trial (part a) has passed, A (no dictionary; COSA's entropy model trained and sent per scene
# from E045's P6) and its 18 runs.
#   scripts/train/tmux_run.sh e048b scripts/train/queue_E048b.sh
STEPS=(wait_trial runs:A)
source "$(dirname "${BASH_SOURCE[0]}")/run_E048.sh"
