#!/usr/bin/env bash
# E094's row files (docs/experiments/E094_fcgs_combined_rates.md): E092's (queue_E092_rows.sh) at the other two rates whose FM E069 trained, lambda
# 16e-4 and 1e-4, over the memory R alone: outputs/E094/rows/lmb<lambda>/R/seed<s>. One pass over a scene; both rates of
# seed 0 first, so that a first reading at every rate comes early. A guest beside the queues (ops/patient_run_ranked.sh); finished files are kept.
#   scripts/train/tmux_run.sh e094rows scripts/train/queue_E094_rows.sh [seeds, default "0 1"] [rates, default "0.0016 0.0001"] [splits, default "train dev"]
# (the training scenes first since 2026-12-28: one drawn part each, 3 to 5 GB of main memory; of dev's scenes all parts are made, and the largest need 7 to 9 GB, which wait for a quieter hour)
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
SEEDS=${1:-0 1}
RATES=${2:-0.0016 0.0001}
SPLITS=${3:-train dev}
NEED=2.3
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
# tensors of 4 MB and more go back to the system when they are freed (as in queue_E092_rows.sh)
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4
export GSCLAB_RAM_MARGIN=5 OMP_WAIT_POLICY=PASSIVE    # (a scene is read once the main memory has room for it and 5 GB beside, what the other jobs have claimed counted off; the scenes that
                                                    # need the least come first: gsclab.fcgs_rows, gsclab.main_memory. Beside E092's last row files if the memory allows it)
export GSCLAB_RAM_RANK=1                      # (a measurement that waits for the main memory goes first)
export GUARD_READINGS=6 AFTER_KILL=again      # (when the card is too full: after the hand probes and the pictures, before the trainings)
for seed in ${SEEDS}; do
    for lam in ${RATES}; do
        OUT=${ROOT}/outputs/E094/rows/lmb${lam}
        mkdir -p "${OUT}"
        for split in ${SPLITS}; do
            for attempt in 1 2 3 4 5 6; do
                [[ -f "${OUT}/seed${seed}.${split}.complete" ]] && break
                echo "[$(date -u +%FT%T)] E094 rows, lambda ${lam}, seed ${seed}, ${split} (attempt ${attempt})"
                GSCLAB_GPU_FRACTION=$(awk -v n="${NEED}" 'BEGIN { printf "%.4f", n / 24 - 0.01 }') scripts/analysis/hand_probes/ops/patient_run_ranked.sh \
                    "e094_rows${seed}" "${NEED}" 120 .venv/bin/python -W ignore -m gsclab.fcgs_rows "${ROOT}/configs/fcgs/e092.yaml" \
                    "data.model_path=${OUT}/_seed${seed}_${split}" mode=rows "split=${split}" "seed=${seed}" "lam=${lam}" "memory=R" "rows_dir=${OUT}/R" \
                    "give_way=e094_rows${seed}" && date -u +%FT%T > "${OUT}/seed${seed}.${split}.complete"
            done
            [[ -f "${OUT}/seed${seed}.${split}.complete" ]] || { echo "[$(date -u +%FT%T)] E094 rows: lambda ${lam}, seed ${seed}, ${split} failed six times"; exit 1; }
            echo "[$(date -u +%FT%T)] E094 rows, lambda ${lam}, seed ${seed}, ${split}: complete"
        done
    done
done
echo "[$(date -u +%FT%T)] E094 rows done"
