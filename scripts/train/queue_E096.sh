#!/usr/bin/env bash
# E096 (docs/experiments/E096_fcgs_thinned_scenes.md): E093's head on thinned scenes: every fifth scene of FCGS's test list with half or a quarter of its Gaussians, lambda 4e-4, seeds 0 and 1.
# Nothing is trained here.
#   1. the thinned scenes (gsclab.thinned_scenes: one pass over each scene's training views);
#   2. FCGS as published on them (gsclab.fcgs_base_bits) and the pictures (gsclab.fcgs_rate_quality);
#   3. after E093's verdict (configs/fcgs/e094_scenes.yaml, by E094's addendum) and E093's own scenes with the same head: the still and the learning head on every row, with the coder's bits.
# One job at a time beside the other queues (gsclab.gpuroom, configs/gpu_order.txt). Resumable: finished runs and scenes are kept. The note's block after every step.
#   scripts/train/tmux_run.sh e096 scripts/train/queue_E096.sh
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e096.json
WAYS=${ROOT}/configs/fcgs/e094_scenes.yaml
OUT=outputs/E096
SET=official/5 RULES="top0.5 top0.25 random0.5" SCENES=20
NEED=4                                        # the scenes (as E093's to E095's) and FCGS's own bits
NEED_PICTURES=3                               # drawing: the scenes' largest has 2.9 M Gaussians (as E094's pictures)
RAM=6                                         # GB of main memory that must be free (and GSCLAB_RAM_MARGIN beside) before a job starts; each scene then asks for its own part
CARD_GB=24
FULL=EPADKGL.att                              # E092's full head
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4
export GSCLAB_RAM_MARGIN=5 GSCLAB_RAM_RANK=1  # (E093's measurements go first when both wait for the main memory)
trap 'rm -f "${RESERVATION}"' EXIT
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
stop() { echo "[$(date -u +%FT%T)] E096 $1: stopping"; exit 1; }
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
idle() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --idle > /dev/null 2>&1; }          # no claim while waiting for another experiment
memory() { .venv/bin/python -m gsclab.main_memory room "${RAM}"; }
reserve() {
    until memory && room "$1" && sleep 30 && memory && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
job() {  # need, name, config, overrides...: one logged job (gsclab.launch) of gsclab.thinned_scenes, three attempts (finished scenes are kept)
    local need=$1 name=$2 config=$3 attempt; shift 3
    for attempt in 1 2 3; do
        [[ -f "${OUT}/${name}/results.json" ]] && return 0
        reserve "${need}"
        echo "[$(date -u +%FT%T)] E096 ${name} starts (reserved ${need} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${need}") .venv/bin/python -m gsclab.launch --exp E096 --name "${name}" --module gsclab.thinned_scenes --config "${config}" --output "${OUT}/${name}" \
            --no-ledger --tags "fcgs,memory,final-head,thinned" -- "$@" < /dev/null
        release
    done
    [[ -f "${OUT}/${name}/results.json" ]] || stop "${name} failed three times"
    echo "[$(date -u +%FT%T)] E096 ${name} done"
}
block() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_thinned_rates > /dev/null || echo "[$(date -u +%FT%T)] E096: the note's block could not be written"; }

# ---------------------------------------------------------------- 1. the thinned scenes
made() { ls "${OUT}"/thinned/{top0.5,top0.25,random0.5}/*/*/point_cloud/iteration_30000/point_cloud.json 2> /dev/null | wc -l; }
for attempt in 1 2 3; do
    [[ $(made) -ge $((3 * SCENES)) ]] && break
    reserve "${NEED_PICTURES}"
    echo "[$(date -u +%FT%T)] E096 thinning (attempt ${attempt})"
    GSCLAB_GPU_FRACTION=$(fraction "${NEED_PICTURES}") .venv/bin/python -W ignore -m gsclab.thinned_scenes "${SET}" "${RULES// /,}"
    release
done
[[ $(made) -ge $((3 * SCENES)) ]] || stop "the scenes could not be thinned"
echo "[$(date -u +%FT%T)] E096 thinned scenes complete"

# ---------------------------------------------------------------- 2. FCGS itself, the pictures
for rule in ${RULES}; do
    job "${NEED}" "base/${rule}" "${ROOT}/configs/fcgs/e095.yaml" by=fcgs_base_bits "scene_set=${rule}:${SET}" lam=0.0004
    job "${NEED_PICTURES}" "quality/${rule}" "${ROOT}/configs/fcgs/e094_quality.yaml" by=fcgs_rate_quality "scene_set=${rule}:${SET}" "rates=['0.0004']"
done

# ---------------------------------------------------------------- 3. the head
until [[ -f "${WAYS}" ]]; do idle; sleep 120; done
HEAD=$(.venv/bin/python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['head'])" "${WAYS}") || stop "no head in ${WAYS}"
arm() { .venv/bin/python -m gsclab.analysis.fcgs_standard_rates arms | .venv/bin/python -c "import json, sys; print(json.load(sys.stdin)[sys.argv[1]])" "$1"; }
STILL=$(arm still) && LEARNING=$(arm learning) || stop "no arms"
[[ ${HEAD} == "${FULL}" ]] && TRAINED=outputs/E092/stage1/R || TRAINED=outputs/E093/head
echo "[$(date -u +%FT%T)] E096 still: ${STILL}; learning: ${LEARNING}; ${TRAINED}"
for seed in 0 1; do
    # (E094 has measured the whole scenes with this head by then, or at least made its coordinates: never two queues at the same file)
    until [[ -f "${TRAINED}/seed${seed}/results.json" && -f "${TRAINED}/seed${seed}/coordinates.pt" ]]; do idle; sleep 120; done
    for rule in ${RULES}; do
        job "${NEED}" "scenes/${rule}/seed${seed}" "${ROOT}/configs/fcgs/e093.yaml" by=fcgs_fused mode=scenes "scene_set=${rule}:${SET}" "seed=${seed}" lam=0.0004 memory=R \
            "arms=${STILL},${LEARNING}" "coded=R,${STILL},${LEARNING}" share=0 "checkpoint=${ROOT}/${TRAINED}/seed${seed}/checkpoint.pt"
        block
    done
done
echo "[$(date -u +%FT%T)] E096 done"
