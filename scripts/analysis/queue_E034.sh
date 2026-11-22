#!/usr/bin/env bash
# E034: the context-headroom map on the theme's three development scenes (docs/experiments/E034_context_headroom.md).
# Nothing is trained. One probe at a time beside the E032 pool and the E033 queue:
# - each probe is capped (gsclab.capped) and starts only when its need fits next to the pool's reservations, the
#   other queues' reservations and the GPU's reported use (gsclab.gpuroom), reserving it in
#   logs/gpu_reservations/e034.json while it runs;
# - a run that fails is retried once with a larger cap (1.5 GB, then 2.5 GB).
# Resumable: runs with outputs/E034/.../context_headroom.json are skipped.
#   scripts/train/tmux_run.sh e034 scripts/analysis/queue_E034.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e034.json
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
trap 'rm -f "${RESERVATION}"' EXIT
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
for scene in counter kitchen bonsai; do
    for lam in 0.002 0.008 0.0006; do
        run=outputs/E023/mipnerf360/${scene}/orbit_lmb${lam}_rotsteps_seed0
        out=outputs/E034/mipnerf360/${scene}/orbit_lmb${lam}_rotsteps_seed0/context_headroom.json
        for need in 1.5 2.5; do
            [[ -f "${out}" ]] && break
            until room "${need}" && sleep 30 && room "${need}"; do sleep 120; done
            mkdir -p "$(dirname "${RESERVATION}")"
            echo "{\"pid\": $$, \"gb\": ${need}}" > "${RESERVATION}"
            fraction=$(awk -v n="${need}" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }')
            echo "[$(date -u +%FT%T)] E034 probe ${run} (cap ${need} GB)"
            (cd third_party/COSA-GS && PYTHONPATH="$(pwd)/../../src:$(pwd)" nice -n 10 ../../.venv/bin/python -m gsclab.capped \
                --gpu-fraction "${fraction}" --threads 4 gsclab.probes.context_headroom --runs "../../${run}") \
                || echo "[$(date -u +%FT%T)] E034 probe failed (cap ${need} GB): ${run}"
            rm -f "${RESERVATION}"
        done
        .venv/bin/python -m gsclab.analysis.context_headroom
    done
done
echo "[$(date -u +%FT%T)] E034 queue done"
