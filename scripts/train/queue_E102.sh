#!/usr/bin/env bash
# E102 (docs/experiments/E102_carried_reader.md): a head that goes from scene to scene without being set back, on real files of the rapid codec (gsclab.fcgs_carried around gsclab.fcgs_rate_files).
#   carried   E093's `fresh`: weights that nothing has taught when the first scene begins, and what the scene before left at every later one
#   onward    E093's `learning` in the same way, from the trained head
# Over heldout100f in the list's order (seed 0) and in the opposite one (seed 1); then the first ten scenes of seed 0 read again, in turn, by another process. After every run the note's block
# (gsclab.analysis.fcgs_carried, beside E093's files). To be started only when E093's H93-S has held (the note says why). Resumable: finished scenes are kept, and what the head knew after the last one.
#   scripts/train/tmux_run.sh e102 scripts/train/queue_E102.sh
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e102.json
OUT=outputs/E102
HEADS=outputs/E093/head
LAM=0.0004
NEED=${NEED:-8}                               # GB of the card with a head (as queue_E093r.sh)
NEED_FRESH=${NEED_FRESH:-11}                  # and with one that keeps the decoded rows on the card for its replay
RAM=${RAM:-6}                                 # GB of main memory that must be free (and GSCLAB_RAM_MARGIN beside) before a job starts
CARD_GB=24
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4
export GSCLAB_RAM_MARGIN=5 GSCLAB_RAM_RANK=2  # (the measurements that a verdict waits for go first)
trap 'rm -f "${RESERVATION}"' EXIT
stop() { echo "[$(date -u +%FT%T)] E102, $1: stopping"; exit 1; }
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
idle() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --idle > /dev/null 2>&1; }          # no claim while waiting
memory() { .venv/bin/python -m gsclab.main_memory room "${RAM}"; }
reserve() {
    until memory && room "$1" && sleep 30 && memory && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
of() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_learning_head arms | .venv/bin/python -c "import json, sys; print(json.load(sys.stdin)[sys.argv[1]])" "$1"; }

files() {  # carried or onward, seed, encode or decode, more settings
    local way=$1 seed=$2 mode=$3 attempt gb=${NEED} folder="rapid/lmb${LAM}/$1_seed$2" set=heldout100f
    shift 3
    [[ ${way} == carried ]] && gb=${NEED_FRESH}
    [[ ${seed} == 1 ]] && set=heldout100f:back
    for attempt in 1 2 3; do
        [[ -f "${OUT}/${folder}/${mode}/results.json" ]] && return 0
        reserve "${gb}"
        echo "[$(date -u +%FT%T)] E102 ${folder} ${mode} starts on ${set} (reserved ${gb} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.launch --exp E102 --name "${folder}/${mode}" --module gsclab.fcgs_carried \
            --config "${ROOT}/configs/fcgs/e094_files.yaml" --output "${OUT}/${folder}/${mode}" --no-ledger --tags "fcgs,memory,final-head,learning,carried,files" -- "mode=${mode}" codec=rapid \
            "arm=E092:R.${arm_of[${way}]}" "checkpoint=${ROOT}/${HEADS}/seed${seed}/checkpoint.pt" "lam=${LAM}" "scene_set=${set}" "files=${ROOT}/${OUT}/${folder}/bin" \
            "written=${ROOT}/${OUT}/${folder}/encode/results.json" "$@" < /dev/null
        release
    done
    [[ -f "${OUT}/${folder}/${mode}/results.json" ]] || stop "${folder} ${mode} failed three times"
}
table() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_carried > /dev/null || echo "[$(date -u +%FT%T)] E102: the note's block could not be written"; }

declare -A arm_of
arm_of[carried]=$(of fresh) && arm_of[onward]=$(of learning) && [[ -n ${arm_of[carried]} && -n ${arm_of[onward]} ]] || stop "E093's ways are not named"
echo "[$(date -u +%FT%T)] E102 carried: ${arm_of[carried]}; onward: ${arm_of[onward]}"
for seed in 0 1; do
    for way in carried onward; do
        files "${way}" "${seed}" encode
        table
    done
done
for way in carried onward; do files "${way}" 0 decode limit=10; done
table
echo "[$(date -u +%FT%T)] E102 done"
