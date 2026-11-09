#!/usr/bin/env bash
# E015 (Set-T with symmetry-breaking offset init; docs/experiments/E015_set_uniform_init.md).
# Waits for the E014 queue (tmux e014) to exit, then
#   Stage A: slot-free Scaffold-GS 15K on playroom with o_k ~ U[-1/2, 1/2]^3 (scaffold15k_set_uniform);
#   gate G15a (pre-registered; gsclab.analysis.set_init --gate);
#   Stage B (only if G15a holds): codec stage S2u (canonical order) seeds 0, 1, then S1u (renderer
#   only) seeds 0, 1, each at λ = 0.016, 0.004, 0.001.
# Resumable: gsclab.launch skips finished runs.
#   scripts/train/tmux_run.sh e015 scripts/train/queue_E015.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
alive() { tmux list-panes -t "$1" -F '#{pane_dead}' 2>/dev/null | grep -q 0; }
while alive e014; do sleep 300; done
echo "[$(date -Is)] e014 has exited; E015 Stage A"
# Training images stay on the CPU (data.data_device=cpu; moved to the GPU per iteration, numerically identical):
# with two E013 jobs on the GPU, the official data_device=cuda pushed memory to the limit (2026-11-09).
.venv/bin/python -m gsclab.jobs scaffold --dataset deep_blending --scenes playroom --scaffold set_uniform --exp E015 \
    --overrides data.data_device=cpu
.venv/bin/python -m gsclab.analysis.set_init
if ! .venv/bin/python -m gsclab.analysis.set_init --gate; then
    echo "[$(date -Is)] G15a does not hold (or Stage A is missing): Stage B is not run"
    exit 0
fi
JOBS=(.venv/bin/python -m gsclab.jobs cosa --dataset deep_blending --scenes playroom --exp E015 --variant set --scaffold set_uniform)
for arm in canonical render; do
    case "${arm}" in
        canonical) overrides=(model.set_renderer=true model.set_canonical_order=true) ;;
        render) overrides=(model.set_renderer=true) ;;
    esac
    for seed in 0 1; do
        for lam in 0.016 0.004 0.001; do
            "${JOBS[@]}" --lambdas "${lam}" --suffix "_${arm}_seed${seed}" --overrides "${overrides[@]}" "train.seed=${seed}"
        done
        .venv/bin/python -m gsclab.analysis.set_init
    done
done
