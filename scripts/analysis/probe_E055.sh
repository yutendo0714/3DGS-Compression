#!/usr/bin/env bash
# E055's probe (docs/experiments/E055_transfer_probe.md): gsclab.probes.transfer on the settings given (default S1 S3),
# as a probe beside the queues (gsclab.gpuroom checked for 1.5 GB, gsclab.capped with 4 threads). In tmux so that it
# outlives the working session. Resumable: each target's report keeps the settings already done.
#   scripts/train/tmux_run.sh e055p scripts/analysis/probe_E055.sh S1 S3
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
SETTINGS=("${@:-S1}")
[[ $# -eq 0 ]] && SETTINGS=(S1 S3)
until .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need 1.5 > /dev/null; do sleep 120; done
echo "[$(date -u +%FT%T)] E055 probe ${SETTINGS[*]} starts"
cd third_party/COSA-GS
PYTHONPATH="${ROOT}/src:$(pwd)" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    ../../.venv/bin/python -m gsclab.capped --gpu-fraction 0.06 --threads 4 gsclab.probes.transfer --settings "${SETTINGS[@]}" \
    2>&1 | grep --line-buffered -v -i "warning\|laspy\|detach()\|return float"
echo "[$(date -u +%FT%T)] E055 probe ${SETTINGS[*]} done"
