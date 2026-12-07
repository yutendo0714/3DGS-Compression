#!/usr/bin/env bash
# E062's probe (docs/experiments/E062_stack.md, descriptive): gsclab.stack_recode on every run
# `gsclab.analysis.stack --jobs` lists (O3's 18 development runs as E059's and E060's, seed 1 first). Each run:
# E059's chosen L snapped, the sensitivities and ReCo-P/s's fit, the stack container decoded and checked, E059's
# container (side) and the stack on the test views (LPIPS included). A probe beside the queues: gsclab.gpuroom
# checked for 4.5 GB, then gsclab.capped at 4.5 GB with 4 threads. Afterwards the note's results block is written.
# In tmux so that it outlives the working session. Resumable: runs with a report are skipped.
#   scripts/train/tmux_run.sh e062p scripts/analysis/probe_E062.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
mapfile -t RUNS < <(.venv/bin/python -m gsclab.analysis.stack --jobs)
until .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need 4.5 > /dev/null; do sleep 120; done
cd third_party/COSA-GS
run() {     # gsclab.stack_recode with its arguments, capped, the training queues' noise filtered out
    PYTHONPATH="${ROOT}/src:$(pwd)" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        ../../.venv/bin/python -m gsclab.capped --gpu-fraction 0.1875 --threads 4 --report-peak gsclab.stack_recode "$@" \
        2>&1 | grep --line-buffered -v -i "warning\|laspy\|detach()\|return float\|^wandb: \|^$"
}
echo "[$(date -u +%FT%T)] E062 probe starts (${#RUNS[@]} runs)"
# one process for every run: starting Python with torch from /workspace (a Windows drive under WSL) takes minutes
# while the training queues write to it
run "${RUNS[@]/#/${ROOT}/}"
cd "${ROOT}"
.venv/bin/python -m gsclab.analysis.stack
echo "[$(date -u +%FT%T)] E062 probe done"
