#!/usr/bin/env bash
# E060's probe (docs/experiments/E060_reco_posthoc.md): gsclab.reco_recode on every run
# `gsclab.analysis.reco_posthoc --jobs` lists (O3's 18 development runs as E059's, seed 1 first). Each run: the
# sensitivities of the training views, the fit, the ReCo-P container decoded and checked, the run's own scene.bin and
# ReCo-P on the test views (LPIPS included). A probe beside the queues: gsclab.gpuroom checked for 4.5 GB, then
# gsclab.capped at 4.5 GB with 4 threads. Afterwards the note's results block is written.
# The trial first, unless it has passed (gsclab.reco_recode --trial on counter lambda 0.002 seed 0: the zero head's
# container against the run's scene.bin, then that run measured into outputs/E060/_trial without W&B).
# In tmux so that it outlives the working session. Resumable: runs with a report are skipped.
#   scripts/train/tmux_run.sh e060p scripts/analysis/probe_E060.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
mapfile -t RUNS < <(.venv/bin/python -m gsclab.analysis.reco_posthoc --jobs)
until .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need 4.5 > /dev/null; do sleep 120; done
cd third_party/COSA-GS
run() {     # gsclab.reco_recode with its arguments, capped, the training queues' noise filtered out
    PYTHONPATH="${ROOT}/src:$(pwd)" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        ../../.venv/bin/python -m gsclab.capped --gpu-fraction 0.1875 --threads 4 --report-peak gsclab.reco_recode "$@" \
        2>&1 | grep --line-buffered -v -i "warning\|laspy\|detach()\|return float\|^wandb: \|^$"
}
if [[ ! -f "${ROOT}/outputs/E060/_trial/passed" ]]; then
    echo "[$(date -u +%FT%T)] E060 trial starts"
    run --trial "${ROOT}/outputs/E023/mipnerf360/counter/orbit_lmb0.002_rotsteps_seed0" \
        || { echo "[$(date -u +%FT%T)] E060 trial failed: stopping"; exit 1; }
    touch "${ROOT}/outputs/E060/_trial/passed"
    echo "[$(date -u +%FT%T)] E060 trial passed"
fi
echo "[$(date -u +%FT%T)] E060 probe starts (${#RUNS[@]} runs)"
# one process for every run: starting Python with torch from /workspace (a Windows drive under WSL) takes minutes
# while the training queues write to it
run "${RUNS[@]/#/${ROOT}/}"
cd "${ROOT}"
.venv/bin/python -m gsclab.analysis.reco_posthoc
echo "[$(date -u +%FT%T)] E060 probe done"
