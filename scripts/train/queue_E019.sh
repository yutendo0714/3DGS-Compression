#!/usr/bin/env bash
# E019 (Orbit Phase 2: Orbit-T on the integer codec with F2; docs/experiments/E019_orbit_int.md).
#   a = deep_blending/playroom: OI seed 0 (3 λ), F2 seed 1 at λ = 0.001 and 0.016 (E004 has the other F2 runs), OI seed 1
#   b = mipnerf360/room: F2 and OI for each λ, seed 0 then seed 1
# Resumable: gsclab.launch skips finished runs. The note's tables are refreshed after every run once
# gsclab.analysis.orbit_int exists.
#   scripts/train/tmux_run.sh e019a scripts/train/queue_E019.sh a
#   scripts/train/tmux_run.sh e019b scripts/train/queue_E019.sh b
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
QUEUE="$1"
echo "[$(date -Is)] E019 queue ${QUEUE}"
F2=(model.latent_context_rounding=true model.observer_log_every=100)
OI=("${F2[@]}" model.orbit_rotation=true model.orbit_channel_steps=true)
run() {  # run <dataset> <scene> <variant> <lambda> <seed>
    local overrides suffix
    if [ "$3" = orbit_int ]; then overrides=("${OI[@]}"); suffix="_rotsteps_round_seed$5"; else overrides=("${F2[@]}"); suffix="_round_seed$5"; fi
    .venv/bin/python -m gsclab.jobs cosa --dataset "$1" --scenes "$2" --exp E019 --variant "$3" --lambdas "$4" \
        --suffix "${suffix}" --overrides "${overrides[@]}" "train.seed=$5"
    if [ -f src/gsclab/analysis/orbit_int.py ]; then .venv/bin/python -m gsclab.analysis.orbit_int; fi
}
if [ "${QUEUE}" = a ]; then
    for lam in 0.004 0.016 0.001; do run deep_blending playroom orbit_int "${lam}" 0; done
    for lam in 0.016 0.001; do run deep_blending playroom xint "${lam}" 1; done
    for lam in 0.004 0.016 0.001; do run deep_blending playroom orbit_int "${lam}" 1; done
else
    for seed in 0 1; do
        for lam in 0.002 0.008 0.0006; do
            run mipnerf360 room xint "${lam}" "${seed}"
            run mipnerf360 room orbit_int "${lam}" "${seed}"
        done
    done
fi
echo "[$(date -Is)] E019 queue ${QUEUE} done"
