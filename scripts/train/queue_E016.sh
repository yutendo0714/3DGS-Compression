#!/usr/bin/env bash
# E016 (ReCo-T: decoder-deterministic region codes in COSA's context; docs/experiments/E016_reco_training.md)
# in the third GPU slot, after E015's decisive runs:
# - E015's gate G15a fails: the e015 queue exits after Stage A, and E016 starts.
# - G15a holds: once E015's six S2u runs exist (they alone decide H15) and the queue has moved on
#   to its first S1u run, the e015 session is stopped, E016's six runs go next, and the E015 queue is
#   then resumed for its descriptive S1u runs (gsclab.launch skips finished runs; the stopped S1u run
#   restarts from scratch).
# R1 = model.reco_blocks=[128,32] model.reco_channels=4 on playroom, seeds 0 and 1,
# λ = 0.016, 0.004, 0.001, from the official Scaffold-GS 15K. Resumable.
#   scripts/train/tmux_run.sh e016 scripts/train/queue_E016.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
alive() { tmux list-panes -t "$1" -F '#{pane_dead}' 2>/dev/null | grep -q 0; }
E015=outputs/E015/deep_blending/playroom
s2u_done() {
    for seed in 0 1; do for lam in 0.016 0.004 0.001; do
        [ -f "${E015}/set_lmb${lam}_canonical_seed${seed}/results.json" ] || return 1
    done; done
    [ -d "${E015}/set_lmb0.016_render_seed0" ]          # the queue has finished set_init and moved on
}
resume_e015=0
while alive e015; do
    if s2u_done; then
        echo "[$(date -Is)] E015's six S2u runs exist: stopping the e015 queue for E016"
        tmux kill-session -t e015
        resume_e015=1
        break
    fi
    sleep 20
done
echo "[$(date -Is)] E016"
JOBS=(.venv/bin/python -m gsclab.jobs cosa --dataset deep_blending --scenes playroom --exp E016 --variant reco)
for seed in 0 1; do
    for lam in 0.016 0.004 0.001; do
        "${JOBS[@]}" --lambdas "${lam}" --suffix "_regions_seed${seed}" \
            --overrides "model.reco_blocks=[128,32]" model.reco_channels=4 "train.seed=${seed}"
    done
    .venv/bin/python -m gsclab.analysis.reco_training
done
if [ "${resume_e015}" -eq 1 ]; then
    echo "[$(date -Is)] resuming the E015 queue (S1u)"
    scripts/train/queue_E015.sh
fi
