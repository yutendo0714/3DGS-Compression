#!/usr/bin/env bash
# E046 part a: the trial, the 18 new DL3DV scenes' official Scaffold-GS 15K, then PD24 (E041's shared prior with the
# dictionary, learnt on 24 scenes) and its 18 runs.
#   scripts/train/tmux_run.sh e046a scripts/train/queue_E046a.sh
STEPS=(trial scenes pretrain:pd24 runs:PD24)
source "$(dirname "${BASH_SOURCE[0]}")/run_E046.sh"
