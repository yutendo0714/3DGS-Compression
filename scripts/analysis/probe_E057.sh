#!/usr/bin/env bash
# E057's probe (docs/experiments/E057_geom_context.md): gsclab.geom_recode on every run `gsclab.analysis.geom_context --jobs`
# lists (O3's 18 development runs, then E053's 18 O3 runs with the A stage, then any E055 DL3DV O3 run; E056's
# container too where it exists), as a probe
# beside the queues (gsclab.gpuroom checked for 2 GB, gsclab.capped with 4 threads), then the note's results block.
# In tmux so that it outlives the working session. Resumable: runs with a report are skipped.
#   scripts/train/tmux_run.sh e057p scripts/analysis/probe_E057.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
mapfile -t RUNS < <(.venv/bin/python -m gsclab.analysis.geom_context --jobs)
until .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need 2.0 > /dev/null; do sleep 120; done
echo "[$(date -u +%FT%T)] E057 probe starts (${#RUNS[@]} runs)"
cd third_party/COSA-GS
# one process for every run: starting Python with torch from /workspace (a Windows drive under WSL) takes minutes
# while the training queues write to it
PYTHONPATH="${ROOT}/src:$(pwd)" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    ../../.venv/bin/python -m gsclab.capped --gpu-fraction 0.08 --threads 4 gsclab.geom_recode "${RUNS[@]/#/${ROOT}/}" \
    2>&1 | grep --line-buffered -v -i "warning\|laspy\|detach()\|return float\|^wandb: \|^$"
cd "${ROOT}"
.venv/bin/python -m gsclab.analysis.geom_context
echo "[$(date -u +%FT%T)] E057 probe done"
