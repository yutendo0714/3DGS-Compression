#!/usr/bin/env bash
# E030 (Set-R stage A; docs/experiments/E030_set_rank.md): the rank-labelled Scaffold-GS 15K on playroom, then the
# gate table. Runs beside the E023 pool and the E029 probe queue:
# - starts when no E029 probe is running and 8 GB fit next to the pool's reservations and the GPU's reported use
#   (gsclab.gpuroom), checked twice 30 s apart;
# - while it runs, it reserves 8 GB in logs/gpu_reservations/e030.json, so E029's probes (which ask gpuroom first)
#   leave room for it; the pool counts it as an external 6.5 GB process;
# - the training process is capped at 0.33 of the card (about 7.9 GB): it fails with an out-of-memory error instead
#   of spilling into shared memory.
#   scripts/train/tmux_run.sh e030 scripts/train/queue_E030.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
NEED=8
RESERVATION=logs/gpu_reservations/e030.json
room() {
    ! pgrep -f "gsclab.probes.step_sources_heldout" > /dev/null &&
        .venv/bin/python -m gsclab.gpuroom --jobs scripts/train/E023.jobs.jsonl --need "${NEED}" > /dev/null
}
until room && sleep 30 && room; do sleep 120; done
mkdir -p "$(dirname "${RESERVATION}")"
echo "{\"pid\": $$, \"gb\": ${NEED}}" > "${RESERVATION}"
trap 'rm -f "${RESERVATION}"' EXIT
echo "[$(date -u +%FT%T)] E030 stage A starts (reserved ${NEED} GB)"
GSCLAB_GPU_FRACTION=0.33 .venv/bin/python -m gsclab.jobs scaffold --dataset deep_blending --scenes playroom \
    --scaffold rank --exp E030 --overrides data.data_device=cpu
.venv/bin/python -m gsclab.analysis.set_rank
.venv/bin/python -m gsclab.analysis.set_rank --gate
echo "[$(date -u +%FT%T)] E030 stage A done"
