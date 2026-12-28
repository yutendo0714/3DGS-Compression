#!/usr/bin/env bash
# E100's row files and the channels' mixtures (docs/experiments/E100_spz_base.md): SPZ's symbols of E069's 480 training scenes (a drawn part each) and of dev's 20, with the 64 nearest decoded rows of
# 8,192 drawn rows a part. The CPU only (about 4 hours a seed, 57 MB a file); it asks for the main memory scene by scene and lets the measurements go first. Finished scenes are kept.
#   scripts/train/tmux_run.sh e100rows scripts/train/queue_E100_rows.sh [seeds, default "0 1"]
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
CONFIG=${ROOT}/configs/fcgs/e100.yaml
OUT=${ROOT}/outputs/E100
SEEDS=${1:-0 1}
export CUDA_VISIBLE_DEVICES= PYTHONPATH=src OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4      # (tensors of 4 MB and more go back to the system when they are freed)
export GSCLAB_RAM_RANK=${GSCLAB_RAM_RANK:-2} GSCLAB_RAM_MARGIN=${GSCLAB_RAM_MARGIN:-6}      # (every measurement and E094's row files go first)
mkdir -p "${OUT}/rows" "${OUT}/marginals"
for seed in ${SEEDS}; do
    for split in train dev; do
        for attempt in 1 2 3; do
            [[ -f "${OUT}/rows/seed${seed}.${split}.complete" ]] && break
            echo "[$(date -u +%FT%T)] E100 rows, seed ${seed}, ${split} (attempt ${attempt})"
            .venv/bin/python -m gsclab.spz_base rows "${CONFIG}" "split=${split}" "seed=${seed}" "rows_dir=${OUT}/rows" workers=3 && date -u +%FT%T > "${OUT}/rows/seed${seed}.${split}.complete"
        done
        [[ -f "${OUT}/rows/seed${seed}.${split}.complete" ]] || { echo "[$(date -u +%FT%T)] E100 rows: seed ${seed}, ${split} failed three times"; exit 1; }
        if [[ ${split} = train && ! -f "${OUT}/marginals/seed${seed}.pt" ]]; then
            .venv/bin/python -m gsclab.spz_base marginals "${CONFIG}" "seed=${seed}" "rows_dir=${OUT}/rows" "marginals=${OUT}/marginals/seed${seed}.pt" || exit 1
        fi
        echo "[$(date -u +%FT%T)] E100 rows, seed ${seed}, ${split}: complete"
    done
done
echo "[$(date -u +%FT%T)] E100 rows done"
