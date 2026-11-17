#!/usr/bin/env bash
# E021 (Orbit's next forms on mipnerf360/room: OL = the full linear gauge, OKR = the learned rotation started at
# the KLT; docs/experiments/E021_orbit_gl.md): twelve float runs dealt round-robin to three queues, seed 0 first.
# O0 / O1 / O3 come from E013 and OK from E020. Resumable: gsclab.launch skips finished runs. The note's tables
# are refreshed after every run once gsclab.analysis.orbit_gl exists.
#   scripts/train/tmux_run.sh e021a scripts/train/queue_E021.sh 0    (and 1, 2 for e021b, e021c)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
queue="$1"
OL=(--suffix _linear model.orbit_linear=true)
OKR=(--suffix _kltrotsteps model.orbit_klt=true model.orbit_rotation=true model.orbit_channel_steps=true)
runs=()
for seed in 0 1; do
    for lam in 0.002 0.008 0.0006; do
        runs+=("OL ${lam} ${seed}" "OKR ${lam} ${seed}")
    done
done
echo "[$(date -Is)] E021 queue ${queue}"
for i in "${!runs[@]}"; do
    [ $((i % 3)) -eq "${queue}" ] || continue
    read -r arm lam seed <<< "${runs[$i]}"
    if [ "${arm}" = OL ]; then spec=("${OL[@]}"); else spec=("${OKR[@]}"); fi
    .venv/bin/python -m gsclab.jobs cosa --dataset mipnerf360 --scenes room --exp E021 --variant orbit_gl \
        --lambdas "${lam}" --suffix "${spec[1]}_seed${seed}" --overrides "${spec[@]:2}" "train.seed=${seed}"
    if [ -f src/gsclab/analysis/orbit_gl.py ]; then .venv/bin/python -m gsclab.analysis.orbit_gl; fi
done
echo "[$(date -Is)] E021 queue ${queue} done"
