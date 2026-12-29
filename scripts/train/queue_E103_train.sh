#!/usr/bin/env bash
# E103's trainings as guests beside the queues (docs/experiments/E103_restored_values.md): the networks of the seeds named, one after the other, trained exactly as queue_E103.sh trains them (the same module,
# config, output and settings). queue_E103.sh asks the card's order for a place of its own, behind E095; a training is small enough for the room that the measurements ahead of it leave free.
# queue_E103.sh passes over a training that is there.
#   scripts/train/tmux_run.sh e103train scripts/train/queue_E103_train.sh "<seeds, default 0 1>" [guest's name, default e093_guest] [GB of the card, default 5]
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
SEEDS=${1:-0 1} NAME=${2:-e093_guest} NEED_TRAIN=${3:-5}                                             # (at full size it had 3.47 GiB allocated at most)
CONFIG=${ROOT}/configs/fcgs/e103.yaml
OUT=outputs/E103
RAM_TRAIN=4                                   # GB of main memory that a training holds
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4            # (all as queue_E103.sh)
export GSCLAB_RAM_MARGIN=5 GSCLAB_RAM_RANK=2 GUARD_READINGS=9 AFTER_KILL=again                        # (a training that the guard stops goes on from its last save)
for seed in ${SEEDS}; do
    out="${OUT}/train/seed${seed}"
    for attempt in 1 2 3 4 5 6; do
        [[ -f "${out}/results.json" ]] && break
        .venv/bin/python -m gsclab.main_memory wait "$$" "${RAM_TRAIN}" "E103's training, seed ${seed},"
        echo "[$(date -u +%FT%T)] E103 train/seed${seed} (a guest of ${NEED_TRAIN} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(awk -v n="${NEED_TRAIN}" 'BEGIN { printf "%.3f", n / 24 }') scripts/analysis/hand_probes/ops/patient_run_ranked.sh "${NAME}" "${NEED_TRAIN}" 120 \
            .venv/bin/python -m gsclab.launch --exp E103 --name "train/seed${seed}" --module gsclab.fcgs_restorer --config "${CONFIG}" --output "${out}" --no-ledger \
            --tags "fcgs,memory,restorer" -- mode=train "seed=${seed}"
    done
    [[ -f "${out}/results.json" ]] || { echo "[$(date -u +%FT%T)] E103 train/seed${seed} failed six times"; exit 1; }
    .venv/bin/python -m gsclab.main_memory drop "$$"
    echo "[$(date -u +%FT%T)] E103 train/seed${seed} done"
done
