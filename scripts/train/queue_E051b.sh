#!/usr/bin/env bash
# E051 part b: once the trial (part a) has passed, GMb (GM's encoder learnt with pretraining seed 1 on E047's six
# DL3DV scenes) and its 18 runs.
#   scripts/train/tmux_run.sh e051b scripts/train/queue_E051b.sh
STEPS=(wait_trial pretrain:gm6b runs:GMb)
source "$(dirname "${BASH_SOURCE[0]}")/run_E051.sh"
