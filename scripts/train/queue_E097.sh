#!/usr/bin/env bash
# E097 (docs/experiments/E097_family_tree.md): is the gain of the memory of decoded rows owed to a row's relatives? Every tenth scene of FCGS's test list from its fourth (10 scenes), trained anew by
# 3DGS's own recipe with every Gaussian's family on record; then the final head on their drawn rows with and without relatives among the candidates.
#   1. the trainings (gsclab.family_tree; one job a scene, seed 0);
#   2. the drawn rows under FM and the head of E093 with six memories (gsclab.family_rows), seed 0, and seed 1 once E093 has trained its head.
# One job at a time beside the other queues (gsclab.gpuroom, configs/gpu_order.txt: last). Resumable by scene: a scene that was stopped in its training starts again. The note's block after step 2.
#   scripts/train/tmux_run.sh e097 scripts/train/queue_E097.sh
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e097.json
OUT=outputs/E097
FIRST=4 EVERY=10                              # the scenes: the 4th, 14th, ... line of the list
NEED_ROWS=3
RAM=4
CARD_GB=24
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4
export GSCLAB_RAM_MARGIN=5 GSCLAB_RAM_RANK=1
trap 'rm -f "${RESERVATION}"' EXIT
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
stop() { echo "[$(date -u +%FT%T)] E097 $1: stopping"; exit 1; }
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
idle() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --idle > /dev/null 2>&1; }          # no claim while waiting for another experiment
memory() { .venv/bin/python -m gsclab.main_memory room "${RAM}"; }
reserve() {
    until memory && room "$1" && sleep 30 && memory && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
job() {  # need, name, module, config, overrides...: one logged job, three attempts
    local need=$1 name=$2 module=$3 config=$4 attempt; shift 4
    for attempt in 1 2 3; do
        [[ -f "${OUT}/${name}/results.json" ]] && return 0
        reserve "${need}"
        echo "[$(date -u +%FT%T)] E097 ${name} starts (reserved ${need} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${need}") .venv/bin/python -m gsclab.launch --exp E097 --name "${name}" --module "${module}" --config "${config}" --output "${OUT}/${name}" \
            --no-ledger --tags "fcgs,memory,family" -- "$@" < /dev/null
        release
    done
    [[ -f "${OUT}/${name}/results.json" ]] || stop "${name} failed three times"
    echo "[$(date -u +%FT%T)] E097 ${name} done"
}
block() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.family_kin > /dev/null || echo "[$(date -u +%FT%T)] E097: the note's block could not be written"; }

# ---------------------------------------------------------------- 1. the scenes trained anew
mapfile -t SCENES < <(awk -F/ -v a="${FIRST}" -v n="${EVERY}" 'NF { k++; if ((k - a) % n == 0 && k >= a) print $2 "/" $3 }' third_party/FCGS/dataset/hash_name_test.txt)
[[ ${#SCENES[@]} -eq 10 ]] || stop "${#SCENES[@]} scenes instead of 10"
need_of() {  # GB for a scene by the size of the released model's file: 1.5 beside 2.2 for a million Gaussians
    awk -v b="$(stat -c %s "/datasets/DL3DV-GS-960P/3DGS/$1/point_cloud/iteration_30000/point_cloud.ply")" 'BEGIN { g = 1.5 + 2.2 * b / 248e6; printf "%.1f", g < 3 ? 3 : g }'
}
for scene in "${SCENES[@]}"; do
    job "$(need_of "${scene}")" "models/seed0/${scene#*/}" gsclab.family_tree "${ROOT}/configs/fcgs/e097.yaml" "scene=${scene#*/}" seed=0
done

# ---------------------------------------------------------------- 2. the head on their rows
LIST=$(printf ",'%s'" "${SCENES[@]#*/}")
for seed in 0 1; do
    until [[ -f "outputs/E093/head/seed${seed}/results.json" ]]; do idle; sleep 120; done
    job "${NEED_ROWS}" "rows/seed${seed}" gsclab.family_rows "${ROOT}/configs/fcgs/e097_rows.yaml" "seed=${seed}" "scenes=[${LIST:1}]"
    block
done
echo "[$(date -u +%FT%T)] E097 done"
