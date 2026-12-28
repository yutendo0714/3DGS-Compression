#!/usr/bin/env bash
# E093's real files (docs/experiments/E093_fcgs_learning_head.md, the addendum of 2026-12-28 on real files): the head that goes on learning, the untaught head that learns inside the scene, and the still head,
# each writing heldout100f with one codec, the rapid one (gsclab.fcgs_rapid through gsclab.fcgs_rate_files with codec=rapid), at 4e-4 and with both seeds. H93-S (learning against fresh) is read on these
# files, and so is E095's line over the scenes' sizes (H95-A: learning against still). In place of the untaught head's counted lanes (queue_E093f.sh, queue_E093g.sh): of the 21 scenes that they had
# finished, the first of the list, the note's block makes the addendum's check. H93-L and H93-H stay with the counted measurement (queue_E093.sh).
#   1. seed 0, then seed 1: learning, fresh, still, all 100 scenes written;
#   2. every tenth file of seed 0 (the list's 1st, 11th, ...) read by another process.
# After every run the note's block. Resumable: finished scenes are kept (as long as the codec's modules stay as they are: a scene's key holds their digests).
#   scripts/train/tmux_run.sh e093r scripts/train/queue_E093r.sh
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e093r.json
OUT=outputs/E093
LAM=0.0004
NEED=${NEED:-8}                               # GB of the card with a head (as queue_E094r.sh)
NEED_FRESH=${NEED_FRESH:-11}                  # and with one that keeps the decoded rows on the card for its replay (2.15 GiB more on the set's first scene)
RAM=${RAM:-6}                                 # GB of main memory that must be free (and GSCLAB_RAM_MARGIN beside) before a job starts
CARD_GB=24
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4
export GSCLAB_RAM_MARGIN=5 GSCLAB_RAM_RANK=1  # (the counted measurements of E092 and E093 go first when both wait for the main memory)
trap 'rm -f "${RESERVATION}"' EXIT
stop() { echo "[$(date -u +%FT%T)] E093 files, $1: stopping"; exit 1; }
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
idle() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --idle > /dev/null 2>&1; }          # no claim while waiting for the coordinates
memory() { .venv/bin/python -m gsclab.main_memory room "${RAM}"; }
reserve() {
    until memory && room "$1" && sleep 30 && memory && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
of() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_learning_head arms | .venv/bin/python -c "import json, sys; print(json.load(sys.stdin)[sys.argv[1]])" "$1"; }

files() {  # way, seed, encode or decode, scene set
    local way=$1 seed=$2 mode=$3 set=$4 attempt gb=${NEED} folder="rapid/lmb${LAM}/$1_seed$2"
    [[ ${way} == fresh ]] && gb=${NEED_FRESH}
    for attempt in 1 2 3; do
        [[ -f "${OUT}/${folder}/${mode}/results.json" ]] && return 0
        reserve "${gb}"
        echo "[$(date -u +%FT%T)] E093 ${folder} ${mode} starts on ${set} (reserved ${gb} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.launch --exp E093 --name "${folder}/${mode}" --module gsclab.fcgs_rate_files \
            --config "${ROOT}/configs/fcgs/e094_files.yaml" --output "${OUT}/${folder}/${mode}" --no-ledger --tags "fcgs,memory,final-head,learning,files" -- "mode=${mode}" codec=rapid \
            "arm=E092:R.${arm_of[${way}]}" "checkpoint=${ROOT}/${OUT}/head/seed${seed}/checkpoint.pt" "lam=${LAM}" "scene_set=${set}" "files=${ROOT}/${OUT}/${folder}/bin" \
            "written=${ROOT}/${OUT}/${folder}/encode/results.json" < /dev/null
        release
    done
    [[ -f "${OUT}/${folder}/${mode}/results.json" ]] || stop "${folder} ${mode} failed three times"
}
table() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_learning_head > /dev/null || echo "[$(date -u +%FT%T)] E093: the note's block could not be written"; }

declare -A arm_of
for way in still learning fresh; do arm_of[${way}]=$(of "${way}") && [[ -n ${arm_of[${way}]} ]] || stop "no arm ${way}"; done
echo "[$(date -u +%FT%T)] E093 files of still: ${arm_of[still]}; learning: ${arm_of[learning]}; fresh: ${arm_of[fresh]}"
for seed in 0 1; do
    until [[ -f "${OUT}/head/seed${seed}/results.json" && -f "${OUT}/head/seed${seed}/coordinates.pt" ]]; do idle; sleep 120; done     # (queue_E093.sh makes the learner's coordinates)
    for way in learning fresh still; do
        files "${way}" "${seed}" encode heldout100f
        table
    done
done
for way in learning fresh still; do files "${way}" 0 decode heldout100f/10; done
table
echo "[$(date -u +%FT%T)] E093 files done"
