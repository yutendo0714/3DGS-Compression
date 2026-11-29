#!/usr/bin/env bash
# E051 part a: the trial, then GDb (GD's block with the dictionary learnt with pretraining seed 1 on E047's six DL3DV
# scenes) and its 18 runs, then the dictionary's use of the pretraining's scenes and of the runs.
#   scripts/train/tmux_run.sh e051a scripts/train/queue_E051a.sh
STEPS=(trial pretrain:gd6b runs:GDb probes:GDb)
source "$(dirname "${BASH_SOURCE[0]}")/run_E051.sh"
