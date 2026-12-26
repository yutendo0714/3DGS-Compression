#!/usr/bin/env bash
# E091's row files (stage 0 of scripts/train/queue_E091.sh: the same module, config, files and marks) without the trainings that
# follow them there: E092 (docs/experiments/E092_fcgs_combined_head.md) reads the same files and replaces those trainings. A guest
# beside the queues (3.0 GB) that gives way to them and goes on with the next file later; what is complete is kept, so E092's
# queue takes over from wherever this stands.
#   scripts/train/tmux_run.sh e091rows scripts/analysis/hand_probes/E091/e091_rows.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
ROOT=$(pwd)
ROWS=${ROOT}/outputs/E091/rows
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 GSCLAB_GPU_FRACTION=0.125
for seed in 0 1; do
    for split in dev train; do
        mark=${ROWS}/seed${seed}/${split}.complete
        [[ -f "${mark}" ]] && continue
        echo "[$(date -u +%FT%T)] E091 rows of seed ${seed}, ${split}"
        scripts/analysis/hand_probes/ops/patient_run.sh e091_guest 3.0 96 .venv/bin/python -W ignore -m gsclab.fcgs_error_train \
            "${ROOT}/configs/fcgs/e091.yaml" "data.model_path=${ROWS}/seed${seed}/_${split}" mode=rows "split=${split}" "seed=${seed}" give_way=e091_guest \
            || { echo "[$(date -u +%FT%T)] E091 rows of seed ${seed}, ${split}: failed"; exit 1; }
        date -u +%FT%T > "${mark}"
        echo "[$(date -u +%FT%T)] E091 rows of seed ${seed}, ${split}: complete"
    done
done
