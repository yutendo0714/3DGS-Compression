#!/usr/bin/env bash
# E084's code_group GPU test (a hand probe of a few minutes, 1.5 GB: the test caps PyTorch at 0.9 GiB, plus the CUDA
# context). Waits for room (gsclab.gpuroom: a hand probe is refused by the budget only), holds a reservation file
# while it runs, and appends to code_group_test.log next to this script.
#     tmux new-session -d -s cgtest scripts/analysis/hand_probes/E084/code_group_test_run.sh
set -u
cd /workspace/3DGS-Compression
DIR=scripts/analysis/hand_probes/E084
LOG=${DIR}/code_group_test.log
RES=logs/gpu_reservations/cgtest.json
NEED=1.5
echo "[$(date -u +%FT%T)] waiting for room (${NEED} GB)" >> "${LOG}"
until .venv/bin/python -m gsclab.gpuroom --jobs scripts/train/E032.jobs.jsonl --need "${NEED}" > /dev/null 2>&1; do
    sleep 20
done
echo "{\"pid\": $$, \"gb\": ${NEED}}" > "${RES}"
echo "[$(date -u +%FT%T)] starts (reserved ${NEED} GB)" >> "${LOG}"
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python "${DIR}/code_group_test.py" >> "${LOG}" 2>&1
rc=$?
rm -f "${RES}"
echo "[$(date -u +%FT%T)] exit ${rc}" >> "${LOG}"
