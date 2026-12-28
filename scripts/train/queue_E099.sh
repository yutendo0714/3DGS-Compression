#!/usr/bin/env bash
# E099's first stage (docs/experiments/E099_fcgs_without_fm.md): the final head and the head without the memory, trained again with nothing of FM shown to them, side by side on E092's row files
# (memory R) with E093's steps and batches. A guest beside the queues, as E093's head (queue_E093_head.sh): it starts only if the card itself has room, gives way to a queue whose job ended, and goes
# on later with the same bits (gsclab.exact_resume). The steps are gsclab.fcgs_without_fm's in fused kernels (gsclab.fcgs_fused_train; the note's addendum of 2026-12-28). It fills gaps: E092's to E096's measurements go first, so it may be stopped by hand at any time (its session and its python) and started again.
#   scripts/train/tmux_run.sh e099 scripts/train/queue_E099.sh [seeds, default "0 1"]
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
CONFIG=${ROOT}/configs/fcgs/e099.yaml
OUT=outputs/E099/train
SEEDS=${1:-0 1}
NEED=2.0                                      # GB of the card (the trial held 1.06 GiB of tensors)
RAM=7                                         # GB of the main memory: 16 buffered files of 0.17 GB, those read ahead, the curve's five, the process
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4
export GSCLAB_RAM_RANK=1 GSCLAB_RAM_MARGIN=${GSCLAB_RAM_MARGIN:-5}
export GUARD_READINGS=8 AFTER_KILL=again      # (when the card is too full: before E092's and E093's trainings)
for seed in ${SEEDS}; do
    until [[ -f "outputs/E092/rows/seed${seed}.dev.complete" && -f "outputs/E092/rows/seed${seed}.train.complete" ]]; do sleep 60; done
    for attempt in 1 2 3 4 5 6; do            # (it goes on from its last save)
        [[ -f "${OUT}/seed${seed}/results.json" ]] && break
        .venv/bin/python -m gsclab.main_memory wait $$ "${RAM}" "E099 seed ${seed}" || exit 1
        echo "[$(date -u +%FT%T)] E099 seed ${seed} (attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(awk -v n="${NEED}" 'BEGIN { printf "%.3f", n / 24 }') scripts/analysis/hand_probes/ops/patient_run_ranked.sh e099_guest "${NEED}" 120 \
            .venv/bin/python -m gsclab.launch --exp E099 --name "train/seed${seed}" --module gsclab.fcgs_fused_train --config "${CONFIG}" --output "${OUT}/seed${seed}" --no-ledger \
            --tags "fcgs,memory,without-fm,train" -- by=fcgs_without_fm mode=train "seed=${seed}" "marginals=${ROOT}/outputs/E099/marginals/seed${seed}.pt" give_way=e099_guest
        rc=$?
        echo "[$(date -u +%FT%T)] E099 seed ${seed}: exit ${rc}"
    done
    [[ -f "${OUT}/seed${seed}/results.json" ]] || { echo "[$(date -u +%FT%T)] E099: seed ${seed} failed six times"; exit 1; }
    echo "[$(date -u +%FT%T)] E099, seed ${seed}: done"
done
echo "[$(date -u +%FT%T)] E099 stage 1 done"
