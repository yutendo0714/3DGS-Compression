#!/usr/bin/env bash
# E043 part a (docs/experiments/E043_two_seeds.md), seed 1 of the axis (the external dictionary): PD, the shared prior and dictionary learnt on DL3DV (E041).
# The steps are in scripts/train/seed1_E043.sh; this part's turn is e043a in configs/gpu_order.txt.
#   scripts/train/tmux_run.sh e043a scripts/train/queue_E043a.sh
ARMS=(PD)
source "$(dirname "${BASH_SOURCE[0]}")/seed1_E043.sh"
