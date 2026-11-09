#!/usr/bin/env bash
# Spare-slot helper for E013 queue A (drjohnson + room; docs/experiments/E013_orbit_g3.md): once the
# E017 queue (tmux e017) has exited, run queue A's list from its far end (room seed 1 first, last λ
# and arm first). gsclab.launch skips finished runs and runs that another live launcher holds
# (launch.lock), so queue A and this helper meet in the middle without training a run twice.
# Garden (queue B) is not touched: two garden runs do not fit on the GPU together.
# The run list, arms and seeds are exactly the pre-registered ones; only the order differs.
#   scripts/train/tmux_run.sh e013c scripts/train/queue_E013_helper.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
alive() { tmux list-panes -t "$1" -F '#{pane_dead}' 2>/dev/null | grep -q 0; }
while alive e017; do sleep 300; done
echo "[$(date -Is)] e017 has exited; helping E013 queue A from the far end"
arms_reversed() {   # dataset scene lambda seed — queue_E013.sh's arms, in reverse order
    local jobs=(.venv/bin/python -m gsclab.jobs cosa --dataset "$1" --scenes "$2" --exp E013 --lambdas "$3")
    "${jobs[@]}" --variant orbit --suffix "_rotsteps_seed$4" \
        --overrides model.orbit_rotation=true model.orbit_channel_steps=true "train.seed=$4"
    "${jobs[@]}" --variant orbit --suffix "_steps_seed$4" --overrides model.orbit_channel_steps=true "train.seed=$4"
    "${jobs[@]}" --variant float --suffix "_seed$4" --overrides "train.seed=$4"
}
for seed in 1 0; do
    for lam in 0.0006 0.008 0.002; do arms_reversed mipnerf360 room "${lam}" "${seed}"; done
    for lam in 0.001 0.016 0.004; do arms_reversed deep_blending drjohnson "${lam}" "${seed}"; done
done
.venv/bin/python -m gsclab.analysis.orbit_g3
