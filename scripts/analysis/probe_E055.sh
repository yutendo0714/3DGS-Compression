#!/usr/bin/env bash
# E055's probe (docs/experiments/E055_transfer_probe.md): gsclab.probes.transfer on the settings given (default S1 S3),
# as a probe beside the queues (gsclab.gpuroom checked for 1.5 GB twice 30 s apart, then reserved in
# logs/gpu_reservations/e055probe.json while it runs, since 12-08: a run of 4 settings takes about 70 minutes, so the
# queues must count it; gsclab.capped with 4 threads). In tmux so that it outlives the working session. Resumable:
# each target's report keeps the settings already done.
#   scripts/train/tmux_run.sh e055p scripts/analysis/probe_E055.sh S1 S3
# GS, PS, FE again with heads started at B0 (the note's 12-06 entry; descriptive; own reports in
# outputs/E055/probe_zero_bias/), the flag after the settings:
#   scripts/train/tmux_run.sh e055z scripts/analysis/probe_E055.sh S1 S2 S3 S4 --zero-bias
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
SETTINGS=("${@:-S1}")
[[ $# -eq 0 ]] && SETTINGS=(S1 S3)
RESERVATION="${ROOT}/logs/gpu_reservations/e055probe.json"
NEED=1.5
mkdir -p "$(dirname "${RESERVATION}")"
trap 'rm -f "${RESERVATION}"' EXIT
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "${NEED}" > /dev/null; }
until room && sleep 30 && room; do sleep 120; done
echo "{\"pid\": $$, \"gb\": ${NEED}}" > "${RESERVATION}"
echo "[$(date -u +%FT%T)] E055 probe ${SETTINGS[*]} starts (reserved ${NEED} GB)"
cd third_party/COSA-GS
PYTHONPATH="${ROOT}/src:$(pwd)" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    ../../.venv/bin/python -m gsclab.capped --gpu-fraction 0.06 --threads 4 gsclab.probes.transfer --settings "${SETTINGS[@]}" \
    2>&1 | grep --line-buffered -v -i "warning\|laspy\|detach()\|return float"
echo "[$(date -u +%FT%T)] E055 probe ${SETTINGS[*]} done"
