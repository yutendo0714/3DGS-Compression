#!/usr/bin/env bash
# E067's exploration (docs/experiments/E067_anchor_pruning.md): gsclab.probes.anchor_pruning on E053's O3 + A seed 0
# (9 runs): the predicted pruning curves, and exact checks with 0.5, 1, 2 and 4% of the anchors left out (O3's own
# container, decoded and evaluated on the test views). It waits for E066's probe (the same 4.5 GB slot), then
# gsclab.gpuroom for 4.5 GB; gsclab.capped at 4.5 GB with 4 threads. Afterwards the note's results block is written.
# Resumable: runs with a report are skipped.
#   scripts/train/tmux_run.sh e067x scripts/analysis/probe_E067x.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
mapfile -t RUNS < <(CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.anchor_pruning --jobs)
until grep -q "E066 probe done" logs/e066p.log 2>/dev/null; do sleep 120; done
until .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need 4.5 > /dev/null; do sleep 120; done
cd third_party/COSA-GS
echo "[$(date -u +%FT%T)] E067 exploration starts (${#RUNS[@]} runs)"
if (( ${#RUNS[@]} )); then
    PYTHONPATH="${ROOT}/src:$(pwd)" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        ../../.venv/bin/python -m gsclab.capped --gpu-fraction 0.1875 --threads 4 --report-peak \
        gsclab.probes.anchor_pruning "${RUNS[@]/#/${ROOT}/}" --exact 0.5 --exact 1 --exact 2 --exact 4 2>&1 \
        | grep --line-buffered -v -i "warning\|laspy\|detach()\|return float\|^$"
fi
cd "${ROOT}"
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.anchor_pruning
echo "[$(date -u +%FT%T)] E067 exploration done"
