#!/usr/bin/env bash
# E066's probe (docs/experiments/E066_stack_on_gm.md): gsclab.stack_recode --head p3 --exp E066 on E053's O3 and GM
# A stages (`gsclab.analysis.stack_gm --jobs`: lambda 0.002, 0.008, 0.0006 x scene x seed, O3 then GM): E059's rule for
# L (the smallest side container of L = 0, 1, 2), the sensitivities, P3(8)'s MLPs fitted, the container decoded and
# checked, the side container and the stack on the test views. A probe beside the queues: gsclab.gpuroom checked for
# 4.5 GB, then gsclab.capped at 4.5 GB with 4 threads. Afterwards the note's results block is written.
# In tmux so that it outlives the working session. Resumable: runs with a report are skipped.
#   scripts/train/tmux_run.sh e066p scripts/analysis/probe_E066.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
mapfile -t RUNS < <(CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.stack_gm --jobs)
until .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need 4.5 > /dev/null; do sleep 120; done
cd third_party/COSA-GS
run() {     # gsclab.stack_recode with its arguments, capped, the training queues' noise filtered out
    PYTHONPATH="${ROOT}/src:$(pwd)" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        ../../.venv/bin/python -m gsclab.capped --gpu-fraction 0.1875 --threads 4 --report-peak gsclab.stack_recode \
        --head p3 --exp E066 "$@" 2>&1 | grep --line-buffered -v -i "warning\|laspy\|detach()\|return float\|^wandb: \|^$"
}
echo "[$(date -u +%FT%T)] E066 probe starts (${#RUNS[@]} runs)"
# one process for every run: starting Python with torch from /workspace (a Windows drive under WSL) takes minutes
# while the training queues write to it
run "${RUNS[@]/#/${ROOT}/}"
cd "${ROOT}"
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.stack_gm
echo "[$(date -u +%FT%T)] E066 probe done"
