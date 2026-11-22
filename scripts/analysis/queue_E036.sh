#!/usr/bin/env bash
# E036: the shape-table probe on the theme's nine development runs (docs/experiments/E036_shape_tables.md).
# Waits for the E034 queue to finish (the same GPU slot), then extracts the symbols run by run (capped, reserved in
# logs/gpu_reservations/e036.json while it holds the GPU) and prices them. Nothing is trained.
#   scripts/train/tmux_run.sh e036 scripts/analysis/queue_E036.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e036.json
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
trap 'rm -f "${RESERVATION}"' EXIT
until grep -q "E034 queue done" logs/e034.log 2>/dev/null; do sleep 300; done
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
need=1.5
until room "${need}" && sleep 30 && room "${need}"; do sleep 120; done
echo "{\"pid\": $$, \"gb\": ${need}}" > "${RESERVATION}"
fraction=$(awk -v n="${need}" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }')
echo "[$(date -u +%FT%T)] E036 starts (cap ${need} GB)"
(cd third_party/COSA-GS && PYTHONPATH="$(pwd)/../../src:$(pwd)" nice -n 10 ../../.venv/bin/python -m gsclab.capped \
    --gpu-fraction "${fraction}" --threads 4 gsclab.probes.shape_tables) || echo "[$(date -u +%FT%T)] E036 failed"
rm -f "${RESERVATION}"
echo "[$(date -u +%FT%T)] E036 done"
