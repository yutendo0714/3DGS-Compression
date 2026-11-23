#!/usr/bin/env bash
# E047 part b: once the trial (part a) has passed, GM (the shared encoder learnt on six DL3DV scenes) and its 18 runs,
# then G (the scene's own encoder) and its 18 runs.
#   scripts/train/tmux_run.sh e047b scripts/train/queue_E047b.sh
STEPS=(wait_trial pretrain:gm6 runs:GM runs:G)
source "$(dirname "${BASH_SOURCE[0]}")/run_E047.sh"
