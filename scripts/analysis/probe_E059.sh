#!/usr/bin/env bash
# E059's probe (docs/experiments/E059_snapped_anchors.md): gsclab.snap_recode on every run
# `gsclab.analysis.snap_anchors --jobs` lists (O3's 18 development runs, seed 1 first; L = 0, 1, 2 each, coded
# from the trained state and evaluated on the test views, LPIPS included), as a probe beside the queues
# (gsclab.gpuroom checked for 4.5 GB, gsclab.capped at 4.5 GB with 4 threads: LPIPS on a 1.6K view needs about 2.5 GB), then the note's results block.
# In tmux so that it outlives the working session. Resumable: runs with a report are skipped.
#   scripts/train/tmux_run.sh e059p scripts/analysis/probe_E059.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
mapfile -t RUNS < <(.venv/bin/python -m gsclab.analysis.snap_anchors --jobs)
until .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need 4.5 > /dev/null; do sleep 120; done
echo "[$(date -u +%FT%T)] E059 probe starts (${#RUNS[@]} runs)"
cd third_party/COSA-GS
# one process for every run: starting Python with torch from /workspace (a Windows drive under WSL) takes minutes
# while the training queues write to it
PYTHONPATH="${ROOT}/src:$(pwd)" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    ../../.venv/bin/python -m gsclab.capped --gpu-fraction 0.1875 --threads 4 gsclab.snap_recode "${RUNS[@]/#/${ROOT}/}" \
    2>&1 | grep --line-buffered -v -i "warning\|laspy\|detach()\|return float\|^wandb: \|^$"
cd "${ROOT}"
.venv/bin/python -m gsclab.analysis.snap_anchors
echo "[$(date -u +%FT%T)] E059 probe done"
