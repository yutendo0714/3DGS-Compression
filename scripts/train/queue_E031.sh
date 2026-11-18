#!/usr/bin/env bash
# E031 (Set-R stage B; docs/experiments/E031_set_rank_codec.md): the rank-labelled Scaffold-GS 15K on room (stage B0),
# gate G31a, then OR = Orbit-T + rank labels + canonical slot order at lambda = 0.0006, 0.002, 0.008, seed 0 then 1.
# One job at a time beside the E023 pool and the E029 probe queue (as queue_E030.sh): each job starts when no E029 probe
# is running and its need fits next to the pool's reservations and the GPU's reported use (gsclab.gpuroom, checked
# twice 30 s apart), reserves that need in logs/gpu_reservations/e031.json while it runs, and is capped with
# GSCLAB_GPU_FRACTION. Resumable: gsclab.jobs skips finished runs.
#   scripts/train/tmux_run.sh e031 scripts/train/queue_E031.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
RESERVATION=logs/gpu_reservations/e031.json
trap 'rm -f "${RESERVATION}"' EXIT
room() {
    ! pgrep -f "gsclab.probes.step_sources_heldout" > /dev/null &&
        .venv/bin/python -m gsclab.gpuroom --jobs scripts/train/E023.jobs.jsonl --need "$1" > /dev/null
}
reserve() {    # reserve <GB>: wait for room, then hold it for this script's process
    until room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }

if [[ ! -f outputs/scaffold15k_rank/mipnerf360/room/results.json ]]; then
    reserve 9
    echo "[$(date -u +%FT%T)] E031 stage B0 starts (reserved 9 GB)"
    GSCLAB_GPU_FRACTION=0.37 .venv/bin/python -m gsclab.jobs scaffold --dataset mipnerf360 --scenes room \
        --scaffold rank --exp E031 --overrides data.data_device=cpu
    release
fi
.venv/bin/python -m gsclab.analysis.set_rank_codec
if ! .venv/bin/python -m gsclab.analysis.set_rank_codec --gate; then
    echo "[$(date -u +%FT%T)] G31a does not hold (or stage B0 is missing): stage B is not run"
    exit 0
fi
for seed in 0 1; do
    for lam in 0.0006 0.002 0.008; do
        out=outputs/E031/mipnerf360/room/orbit_rank_lmb${lam}_seed${seed}
        [[ -f "${out}/results.json" ]] && continue
        reserve 8
        echo "[$(date -u +%FT%T)] E031 OR lambda ${lam} seed ${seed} starts (reserved 8 GB)"
        GSCLAB_GPU_FRACTION=0.33 .venv/bin/python -m gsclab.jobs cosa --dataset mipnerf360 --scenes room --exp E031 \
            --variant orbit_rank --scaffold rank --lambdas "${lam}" --suffix "_seed${seed}" \
            --overrides model.orbit_rotation=true model.orbit_channel_steps=true model.rank_renderer=true \
            model.rank_canonical_order=true "train.seed=${seed}"
        release
        [[ -f "${out}/results.json" ]] && .venv/bin/python -m gsclab.analysis.decode_check "${out}"
        .venv/bin/python -m gsclab.analysis.set_rank_codec
    done
done
echo "[$(date -u +%FT%T)] E031 queue done"
