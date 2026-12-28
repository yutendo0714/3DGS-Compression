#!/usr/bin/env bash
# E096 (docs/experiments/E096_fcgs_thinned_scenes.md): E093's head on thinned scenes: every fifth scene of FCGS's test list with half or a quarter of its Gaussians, lambda 4e-4, seeds 0 and 1.
# Nothing is trained here.
#   1. the thinned scenes (gsclab.thinned_scenes: one pass over each scene's training views);
#   2. the pictures (gsclab.fcgs_rate_quality), and real files of F0 and FM by the codec that writes every arm's (gsclab.fcgs_rapid through gsclab.fcgs_rate_files, codec=rapid; the note's addendum);
#   3. after E093's verdict (configs/fcgs/e094_scenes.yaml, by E094's addendum) and once E093's queue has made the head's coordinates: the head's files.
# Reading back by another process: of the judged arm's seed 0 every file, of the other arms' four scenes a rule.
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
NEED_BARE=${NEED_BARE:-4}                     # files without a head
NEED_FILES=${NEED_FILES:-7}                   # and with one
NEED_PICTURES=3                               # drawing: the scenes' largest has 2.9 M Gaussians (as E094's pictures)
RAM=6                                         # GB of main memory that must be free (and GSCLAB_RAM_MARGIN beside) before a job starts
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

# ---------------------------------------------------------------- 2. the pictures, the files without a head
files() {  # need, rule, the run's folder below files/<rule>/lmb0.0004, arm, checkpoint or -, encode or decode, scene set
    local folder="files/$2/lmb0.0004/$3" given=()
    [[ $5 == - ]] || given+=("checkpoint=${ROOT}/$5")
    job "$1" "${folder}/$6" "${ROOT}/configs/fcgs/e094_files.yaml" by=fcgs_rate_files "mode=$6" codec=rapid "arm=$4" lam=0.0004 "scene_set=$2:$7" "files=${ROOT}/${OUT}/${folder}/bin" \
        "written=${ROOT}/${OUT}/${folder}/encode/results.json" "${given[@]}"
}
FEW=official/25                               # the first, sixth, eleventh and sixteenth of SET's scenes
for rule in ${RULES}; do
    job "${NEED_PICTURES}" "quality/${rule}" "${ROOT}/configs/fcgs/e094_quality.yaml" by=fcgs_rate_quality "scene_set=${rule}:${SET}" "rates=['0.0004']"
    files "${NEED_BARE}" "${rule}" F0 F0 - encode "${SET}"
    for seed in 0 1; do files "${NEED_BARE}" "${rule}" "FM_seed${seed}" FM "outputs/E069/lmb0.0004/FM_seed${seed}_80k/checkpoint.pt" encode "${SET}"; done
    files "${NEED_BARE}" "${rule}" F0 F0 - decode "${FEW}"
    files "${NEED_BARE}" "${rule}" FM_seed0 FM outputs/E069/lmb0.0004/FM_seed0_80k/checkpoint.pt decode "${FEW}"
done
block

# ---------------------------------------------------------------- 3. the head
until [[ -f "${WAYS}" ]]; do idle; sleep 120; done
of_ways() { .venv/bin/python -c "import sys, yaml; w = yaml.safe_load(open(sys.argv[1])); print($1)" "${WAYS}"; }
HEAD=$(of_ways "w['head']") && JUDGED=$(of_ways "w['judged']") && ARMS=$(of_ways "' '.join(w['arms'])") || stop "no head or arms in ${WAYS}"
[[ ${HEAD} == "${FULL}" ]] && TRAINED=outputs/E092/stage1/R || TRAINED=outputs/E093/head
echo "[$(date -u +%FT%T)] E096 ${HEAD}: ${ARMS}, judged ${JUDGED}; ${TRAINED}"
for seed in 0 1; do
    # (a head that learns needs its coordinates, which E093's or E094's queue makes: never two queues at the same file)
    until [[ -f "${TRAINED}/seed${seed}/results.json" && ( " ${ARMS} " != *" learning "* || -f "${TRAINED}/seed${seed}/coordinates.pt" ) ]]; do idle; sleep 120; done
    for rule in ${RULES}; do
        for way in ${ARMS}; do
            arm="E092:R.$(of_ways "w['arms']['${way}']")"
            files "${NEED_FILES}" "${rule}" "${way}_seed${seed}" "${arm}" "${TRAINED}/seed${seed}/checkpoint.pt" encode "${SET}"
            [[ ${seed} == 0 ]] || continue
            set=${FEW}; [[ ${way} == "${JUDGED}" ]] && set=${SET}
            files "${NEED_FILES}" "${rule}" "${way}_seed0" "${arm}" "${TRAINED}/seed0/checkpoint.pt" decode "${set}"
        done
        block
    done
done
echo "[$(date -u +%FT%T)] E096 done"
