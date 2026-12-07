#!/usr/bin/env bash
# E065's exploration (docs/experiments/E065_reco_small_heads.md, descriptive): gsclab.probes.reco_predictors on the seed-0 A stages of O3
# (E053: counter, kitchen, bonsai x lambda 0.0006, 0.002, 0.008), not the 18 runs that E065's verdict will use.
# A probe beside the queues: gsclab.gpuroom checked for 4.5 GB, then gsclab.capped at 4.5 GB with 4 threads.
# In tmux so that it outlives the working session. Resumable: runs with a report are skipped.
#   scripts/train/tmux_run.sh e065x scripts/analysis/probe_E065x.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RUNS=()
for lam in 0.002 0.008 0.0006; do
    for scene in counter kitchen bonsai; do
        RUNS+=("${ROOT}/outputs/E053/mipnerf360/${scene}/orbit_lmb${lam}_rotsteps_seed0_anneal")
    done
done
until .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need 4.5 > /dev/null; do sleep 120; done
echo "[$(date -u +%FT%T)] E065 exploration starts (${#RUNS[@]} runs)"
cd third_party/COSA-GS
PYTHONPATH="${ROOT}/src:$(pwd)" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    ../../.venv/bin/python -m gsclab.capped --gpu-fraction 0.1875 --threads 4 --report-peak gsclab.probes.reco_predictors --exp E065 --hidden 4 8 "${RUNS[@]}" \
    2>&1 | grep --line-buffered -v -i "warning\|laspy\|detach()\|return float\|^wandb: \|^$"
cd "${ROOT}"
echo "[$(date -u +%FT%T)] E065 exploration done"
