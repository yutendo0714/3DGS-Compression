#!/usr/bin/env bash
# E022 (ReCo-S: per-anchor quantisation steps from the decoded context, on Orbit-T, mipnerf360/room;
# docs/experiments/E022_reco_steps.md): twelve float runs dealt round-robin to three queues, seed 0 first.
# Queue i waits for E021's queue i (the same GPU slot) to print its "done" line, so the slot does not sit idle.
# O3 comes from E013. Resumable: gsclab.launch skips finished runs. The note's tables are refreshed after every
# run once gsclab.analysis.reco_steps exists.
#   scripts/train/tmux_run.sh e022a scripts/train/queue_E022.sh 0    (and 1, 2 for e022b, e022c)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
queue="$1"
previous="logs/e021$(printf "\\x$(printf %x $((97 + queue)))").log"
echo "[$(date -Is)] E022 queue ${queue}: waiting for ${previous} to finish"
until grep -q "E021 queue ${queue} done" "${previous}" 2>/dev/null; do sleep 60; done
ORBIT=(model.orbit_rotation=true model.orbit_channel_steps=true)
RS=(og "model.reco_step_streams=[offset,gaussian_scaling]")
RSF=(ogf "model.reco_step_streams=[offset,gaussian_scaling,feat]")
runs=()
for seed in 0 1; do
    for lam in 0.002 0.008 0.0006; do
        runs+=("RS ${lam} ${seed}" "RSF ${lam} ${seed}")
    done
done
echo "[$(date -Is)] E022 queue ${queue}"
for i in "${!runs[@]}"; do
    [ $((i % 3)) -eq "${queue}" ] || continue
    read -r arm lam seed <<< "${runs[$i]}"
    if [ "${arm}" = RS ]; then spec=("${RS[@]}"); else spec=("${RSF[@]}"); fi
    .venv/bin/python -m gsclab.jobs cosa --dataset mipnerf360 --scenes room --exp E022 --variant reco_steps \
        --lambdas "${lam}" --suffix "_rotsteps_${spec[0]}_seed${seed}" --overrides "${ORBIT[@]}" "${spec[1]}" "train.seed=${seed}"
    if [ -f src/gsclab/analysis/reco_steps.py ]; then .venv/bin/python -m gsclab.analysis.reco_steps; fi
done
echo "[$(date -Is)] E022 queue ${queue} done"
