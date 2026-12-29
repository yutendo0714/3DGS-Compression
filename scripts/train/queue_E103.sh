#!/usr/bin/env bash
# E103 (docs/experiments/E103_restored_values.md): FCGS's decoded numbers given back better by a network that all scenes share and a last layer that each scene sends (gsclab.fcgs_restorer).
#   train      seeds 0 and 1: the networks near, own, dict and pooled side by side, one of a kind for all three rates
#   official   the test views of the 100 scenes at the three rates: near of both seeds, with the scene's layer and with nothing sent, beside FCGS's own decoding
#   controls   every fourth of them at 4e-4 and 16e-4: means (nothing taught), own, dict and pooled of both seeds, each with a layer of the same kind
#   read       every tenth of them: the layers of seed 0 read from their files by another process
#   standard   the 13 standard scenes, as official
# After every run the note's block (gsclab.analysis.fcgs_restored_colours). Pictures are resumable by scene; a stopped training goes on from its last save.
#   scripts/train/tmux_run.sh e103 scripts/train/queue_E103.sh
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e103.json
OUT=outputs/E103
CONFIG=${ROOT}/configs/fcgs/e103.yaml
NEED_TRAIN=${NEED_TRAIN:-6}                   # GB of the card, at every attempt or attempt by attempt (the scenes go by their size: a run that the largest ones stop goes on with more room)
NEED=${NEED:-7 11 11}
NEED_STANDARD=${NEED_STANDARD:-7 13 13}       # (bicycle: 6.1 M Gaussians)
RAM=${RAM:-6}                                 # GB of main memory that must be free (and GSCLAB_RAM_MARGIN beside) before a job starts
CARD_GB=24
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4
export GSCLAB_RAM_MARGIN=5 GSCLAB_RAM_RANK=2  # (the measurements that a verdict waits for go first)
trap 'rm -f "${RESERVATION}"' EXIT
stop() { echo "[$(date -u +%FT%T)] E103, $1: stopping"; exit 1; }
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
memory() { .venv/bin/python -m gsclab.main_memory room "${RAM}"; }
reserve() {
    until memory && room "$1" && sleep 30 && memory && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }

run() {  # GB of the card (one number, or one for each attempt), name (also the folder), settings: up to three attempts
    local gbs name=$2 attempt gb
    read -r -a gbs <<< "$1"
    shift 2
    for attempt in 1 2 3; do
        [[ -f "${OUT}/${name}/results.json" ]] && return 0
        gb=${gbs[$((attempt - 1))]:-${gbs[-1]}}
        reserve "${gb}"
        echo "[$(date -u +%FT%T)] E103 ${name} starts (reserved ${gb} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.launch --exp E103 --name "${name}" --module gsclab.fcgs_restorer --config "${CONFIG}" --output "${OUT}/${name}" --no-ledger \
            --tags "fcgs,memory,restorer" -- "$@" < /dev/null
        release
    done
    [[ -f "${OUT}/${name}/results.json" ]] || stop "${name} failed three times"
}
table() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_restored_colours > /dev/null || echo "[$(date -u +%FT%T)] E103: the note's block could not be written"; }
arm() { echo "$1: {net: ${ROOT}/${OUT}/train/seed$2/checkpoint.pt, kind: $3, layer: true${4:+, $4}}"; }

for seed in 0 1; do run "${NEED_TRAIN}" "train/seed${seed}" mode=train "seed=${seed}"; done

near="{$(arm near_seed0 0 near "bare: true"), $(arm near_seed1 1 near "bare: true")}"
controls="{$(arm means 0 means), $(arm own_seed0 0 own), $(arm own_seed1 1 own), $(arm dict_seed0 0 dict), $(arm dict_seed1 1 dict), $(arm pooled_seed0 0 pooled), $(arm pooled_seed1 1 pooled)}"
both="whole=near_seed0,near_seed1"
for lam in 0.0004 0.0016 0.0001; do run "${NEED}" "quality/official/lmb${lam}" mode=quality "lam=${lam}" scene_set=official "arms=${near}" "${both}"; table; done
for lam in 0.0004 0.0016; do run "${NEED}" "quality/controls/lmb${lam}" mode=quality "lam=${lam}" scene_set=official/4 "arms=${controls}"; table; done
for lam in 0.0004 0.0016 0.0001; do
    run "${NEED}" "quality/read/lmb${lam}" mode=quality "lam=${lam}" scene_set=official/10 "arms={$(arm near_seed0 0 near)}" "layers=${ROOT}/${OUT}/quality/official/lmb${lam}/layers"
    table
done
for lam in 0.0004 0.0016 0.0001; do run "${NEED_STANDARD}" "quality/standard/lmb${lam}" mode=quality "lam=${lam}" scene_set=standard "arms=${near}" "${both}"; table; done
echo "[$(date -u +%FT%T)] E103 done"
