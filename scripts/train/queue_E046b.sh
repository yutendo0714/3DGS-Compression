#!/usr/bin/env bash
# E046 part b: once PD24's pretraining (part a) is done, P24 (E045's shared prior without the dictionary, learnt on
# the same 24 scenes) and its 18 runs.
#   scripts/train/tmux_run.sh e046b scripts/train/queue_E046b.sh
STEPS=(wait_pretrain:pd24 pretrain:p24 runs:P24)
source "$(dirname "${BASH_SOURCE[0]}")/run_E046.sh"
