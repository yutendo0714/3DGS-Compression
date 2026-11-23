#!/usr/bin/env bash
# E047 part a: the trial, then GD (the shared block with the dictionary learnt on six DL3DV scenes) and its 18 runs.
#   scripts/train/tmux_run.sh e047a scripts/train/queue_E047a.sh
STEPS=(trial pretrain:gd6 runs:GD)
source "$(dirname "${BASH_SOURCE[0]}")/run_E047.sh"
