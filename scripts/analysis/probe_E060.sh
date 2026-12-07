#!/usr/bin/env bash
# E060's probe (docs/experiments/E060_reco_posthoc.md): gsclab.reco_recode on every run
# `gsclab.analysis.reco_posthoc --jobs` lists (O3's 18 development runs as E059's, seed 1 first). Each run: the
# sensitivities of the training views, the fit, the ReCo-P container decoded and checked, the run's own scene.bin and
# ReCo-P on the test views (LPIPS included). A probe beside the queues: gsclab.gpuroom checked for 4.5 GB, then
# gsclab.capped at 4.5 GB with 4 threads. Afterwards the note's results block is written.
# In tmux so that it outlives the working session. Resumable: runs with a report are skipped.
#   scripts/train/tmux_run.sh e060p scripts/analysis/probe_E060.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
mapfile -t RUNS < <(.venv/bin/python -m gsclab.analysis.reco_posthoc --jobs)
until .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need 4.5 > /dev/null; do sleep 120; done
echo "[$(date -u +%FT%T)] E060 probe starts (${#RUNS[@]} runs)"
cd third_party/COSA-GS
# one process for every run: starting Python with torch from /workspace (a Windows drive under WSL) takes minutes
# while the training queues write to it
PYTHONPATH="${ROOT}/src:$(pwd)" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    ../../.venv/bin/python -m gsclab.capped --gpu-fraction 0.1875 --threads 4 --report-peak gsclab.reco_recode \
    "${RUNS[@]/#/${ROOT}/}" 2>&1 | grep --line-buffered -v -i "warning\|laspy\|detach()\|return float\|^wandb: \|^$"
cd "${ROOT}"
.venv/bin/python -m gsclab.analysis.reco_posthoc
echo "[$(date -u +%FT%T)] E060 probe done"
