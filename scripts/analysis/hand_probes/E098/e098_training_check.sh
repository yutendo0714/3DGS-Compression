#!/usr/bin/env bash
# Does a head that learns with fused kernels (gsclab.fcgs_fused_train) come out as one that learns with the plain ones? E093's head, seed 0, once more from its first step: the same rows, batches,
# steps, weights and config as outputs/E093/head/seed0, whose curve on dev's five scenes (every 1,000 steps) it is compared with; the rule stands in E098's note (12-28) and was written before the start.
# A guest beside the queues; it saves every 500 steps, goes on after a stop, and is ended by hand when enough of the curve is there.
#   scripts/train/tmux_run.sh fusedcheck scripts/analysis/hand_probes/E098/e098_training_check.sh
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
ROOT=$(pwd)
CONFIG=${ROOT}/configs/fcgs/e093.yaml
OUT=outputs/E098/fused_training/seed0
NEED=2.0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4
export GUARD_READINGS=9 AFTER_KILL=again GSCLAB_RAM_MARGIN=2.5
ARMS=$(.venv/bin/python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['head_arms'])" "${CONFIG}") || exit 1
.venv/bin/python -m gsclab.main_memory wait $$ 13 "the training with fused kernels (a check)"
GSCLAB_GPU_FRACTION=$(awk -v n="${NEED}" 'BEGIN { printf "%.3f", n / 24 }') scripts/analysis/hand_probes/ops/patient_run_ranked.sh e092_guest "${NEED}" 120 \
    .venv/bin/python -m gsclab.launch --exp E098 --name "fused_training/seed0" --module gsclab.fcgs_fused_train --config "${CONFIG}" --output "${OUT}" --no-ledger \
    --tags "fcgs,memory,final-head,train,fused" -- mode=train seed=0 memory=R "arms=${ARMS}" "rows_dir=${ROOT}/outputs/E092/rows/R" give_way=e092_guest
rc=$?
echo "[$(date -u +%FT%T)] the check ended with ${rc}"
