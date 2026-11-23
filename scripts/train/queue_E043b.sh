#!/usr/bin/env bash
# E043 part b (docs/experiments/E043_two_seeds.md), seed 1 of the foundation (form 3): O0, the official float codec (E023), its reference; SB (E038) and SBF (E042).
# The steps are in scripts/train/seed1_E043.sh; this part's turn is e043b in configs/gpu_order.txt.
#   scripts/train/tmux_run.sh e043b scripts/train/queue_E043b.sh
ARMS=(O0 SB SBF)
source "$(dirname "${BASH_SOURCE[0]}")/seed1_E043.sh"
