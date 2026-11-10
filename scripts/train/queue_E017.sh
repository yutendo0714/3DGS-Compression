#!/usr/bin/env bash
# E017 (Set-T with the renderer swapped at the codec stage, from the official Scaffold-GS 15K;
# docs/experiments/E017_set_swap.md). Waits for the E018 queue (tmux e018) to exit, then
#   Stage A: S2o (canonical order) at λ = 0.004, seed 0; gate G17a (gsclab.analysis.set_swap --gate);
#   Stage B (only if G17a holds): the other five S2o runs (they decide H17), then S1o (renderer only).
# Resumable: gsclab.launch skips finished runs.
#   scripts/train/tmux_run.sh e017 scripts/train/queue_E017.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
alive() { tmux list-panes -t "$1" -F '#{pane_dead}' 2>/dev/null | grep -q 0; }
# 2026-11-10: first started after E016 and stopped at 01:23 (GPU memory, see the note's execution log);
# now after E018, with the shared head's activations recomputed in the backward pass (set_activation_checkpoint).
while alive e018; do sleep 300; done
echo "[$(date -Is)] e018 has exited; E017 Stage A"
JOBS=(.venv/bin/python -m gsclab.jobs cosa --dataset deep_blending --scenes playroom --exp E017 --variant set --scaffold official)
CANONICAL=(model.set_renderer=true model.set_canonical_order=true)
RENDER=(model.set_renderer=true)
"${JOBS[@]}" --lambdas 0.004 --suffix _canonical_seed0 --overrides "${CANONICAL[@]}" train.seed=0
.venv/bin/python -m gsclab.analysis.set_swap
if ! .venv/bin/python -m gsclab.analysis.set_swap --gate; then
    echo "[$(date -Is)] G17a does not hold (or Stage A is missing): Stage B is not run"
    exit 0
fi
for seed in 0 1; do
    for lam in 0.016 0.004 0.001; do
        "${JOBS[@]}" --lambdas "${lam}" --suffix "_canonical_seed${seed}" --overrides "${CANONICAL[@]}" "train.seed=${seed}"
    done
done
.venv/bin/python -m gsclab.analysis.set_swap
for seed in 0 1; do
    for lam in 0.016 0.004 0.001; do
        "${JOBS[@]}" --lambdas "${lam}" --suffix "_render_seed${seed}" --overrides "${RENDER[@]}" "train.seed=${seed}"
    done
    .venv/bin/python -m gsclab.analysis.set_swap
done
