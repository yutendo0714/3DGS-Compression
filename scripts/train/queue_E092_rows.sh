#!/usr/bin/env bash
# E092's row files (docs/experiments/E092_fcgs_combined_head.md): FM is frozen, so what it gives for a drawn row is computed once. One pass
# over a scene (gsclab.fcgs_combined_train mode=rows) writes the files of both memories, R and Rp, into outputs/E092/rows/<memory>/seed<s>;
# dev before the training scenes, the seeds in the order given. A guest beside the queues (scripts/analysis/hand_probes/ops/patient_run_ranked.sh:
# it starts only if the card itself has room, and gives way to a queue whose job ended, to go on later; stopped when the card is too full, it
# goes on five minutes later); finished files are kept.
#   scripts/train/tmux_run.sh e092rows scripts/train/queue_E092_rows.sh [seeds, default "0 1"]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
OUT=${ROOT}/outputs/E092/rows
SEEDS=${1:-0 1}
NEED=2.3
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
# tensors of 4 MB and more go back to the system when they are freed (glibc kept about 4 GB of them in its heap, 2026-12-26)
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4
export GUARD_READINGS=6 AFTER_KILL=again      # (when the card is too full: after the hand probes and the pictures, before the trainings)
mkdir -p "${OUT}"
for seed in ${SEEDS}; do
    for split in dev train; do
        for attempt in 1 2 3 4 5 6; do
            [[ -f "${OUT}/seed${seed}.${split}.complete" ]] && break
            echo "[$(date -u +%FT%T)] E092 rows, seed ${seed}, ${split} (attempt ${attempt})"
            GSCLAB_GPU_FRACTION=$(awk -v n="${NEED}" 'BEGIN { printf "%.4f", n / 24 - 0.01 }') scripts/analysis/hand_probes/ops/patient_run_ranked.sh \
                "e092_rows${seed}" "${NEED}" 120 .venv/bin/python -W ignore -m gsclab.fcgs_combined_train "${ROOT}/configs/fcgs/e092.yaml" \
                "data.model_path=${OUT}/_seed${seed}_${split}" mode=rows "split=${split}" "seed=${seed}" "memory=R,Rp" "rows_dir=${OUT}" \
                "give_way=e092_rows${seed}" && date -u +%FT%T > "${OUT}/seed${seed}.${split}.complete"
        done
        [[ -f "${OUT}/seed${seed}.${split}.complete" ]] || { echo "[$(date -u +%FT%T)] E092 rows: seed ${seed}, ${split} failed six times"; exit 1; }
        echo "[$(date -u +%FT%T)] E092 rows, seed ${seed}, ${split}: complete"
    done
done
echo "[$(date -u +%FT%T)] E092 rows done"
