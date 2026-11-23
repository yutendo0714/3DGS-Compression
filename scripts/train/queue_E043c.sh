#!/usr/bin/env bash
# E043 part c (docs/experiments/E043_two_seeds.md), seed 1 of the per-scene dictionaries: OD (E033), OS and OSD (E037).
# The steps are in scripts/train/seed1_E043.sh; this part's turn is e043c in configs/gpu_order.txt.
#   scripts/train/tmux_run.sh e043c scripts/train/queue_E043c.sh
ARMS=(OD OS OSD)
source "$(dirname "${BASH_SOURCE[0]}")/seed1_E043.sh"
