#!/usr/bin/env bash
# E094's first stage in a second lane (docs/experiments/E094_fcgs_combined_rates.md): one head, of the rate and seed named, trained exactly as queue_E094.sh trains it (the same module, config, arms and row
# files). queue_E094.sh takes its four heads in a fixed order and waits for the row files of the next one, while another head's rows may lie ready; this lane takes that one, and queue_E094.sh passes over a
# head that is there. Start it only for a head that queue_E094.sh will not reach before this lane has ended. A guest beside the queues, under a reservation's name of its own.
#   scripts/train/tmux_run.sh e094head scripts/train/queue_E094_head.sh <lambda> <seed> [guest's name, default e093_guest]
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
LAM=$1 SEED=$2 NAME=${3:-e093_guest}
CONFIG=${ROOT}/configs/fcgs/e093.yaml
ROWS=outputs/E094/rows/lmb${LAM}
OUT=outputs/E094/stage1/lmb${LAM}/seed${SEED}
NEED_TRAIN=2.0
RAM_TRAIN=13                                  # GB of main memory that the training holds: claimed before it starts
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4
export GSCLAB_RAM_MARGIN=5 GSCLAB_RAM_RANK=1 GUARD_READINGS=9 AFTER_KILL=again                       # (all as queue_E094.sh)
FORM=$(.venv/bin/python -c "from gsclab.analysis.fcgs_learning_head import chosen_form; print(chosen_form())") || exit 1
FULL=EPADKGL.att
echo "[$(date -u +%FT%T)] E094 second lane: lambda ${LAM} seed ${SEED}, ${FORM} and ${FULL}, waits for its row files"
until [[ -f "${ROWS}/seed${SEED}.dev.complete" && -f "${ROWS}/seed${SEED}.train.complete" ]]; do sleep 60; done
for attempt in 1 2 3 4 5 6; do                # (it goes on from its last save)
    [[ -f "${OUT}/results.json" ]] && break
    .venv/bin/python -m gsclab.main_memory wait "$$" "${RAM_TRAIN}" "E094's training, lambda ${LAM} seed ${SEED} (second lane),"
    echo "[$(date -u +%FT%T)] E094 stage 1 lambda ${LAM} seed ${SEED} (second lane, attempt ${attempt})"
    GSCLAB_GPU_FRACTION=$(awk -v n="${NEED_TRAIN}" 'BEGIN { printf "%.3f", n / 24 }') scripts/analysis/hand_probes/ops/patient_run_ranked.sh "${NAME}" "${NEED_TRAIN}" 120 \
        .venv/bin/python -m gsclab.launch --exp E094 --name "stage1/lmb${LAM}/seed${SEED}" --module gsclab.fcgs_fused_train --config "${CONFIG}" --output "${OUT}" --no-ledger \
        --tags "fcgs,memory,final-head,rates,stage1" -- mode=train "seed=${SEED}" "lam=${LAM}" memory=R "arms=${FORM},${FULL}" "rows_dir=${ROOT}/${ROWS}/R" "give_way=${NAME}"
done
[[ -f "${OUT}/results.json" ]] || { echo "[$(date -u +%FT%T)] E094 second lane: lambda ${LAM} seed ${SEED} failed six times"; exit 1; }
echo "[$(date -u +%FT%T)] E094 second lane: lambda ${LAM} seed ${SEED} done"
