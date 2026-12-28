#!/usr/bin/env bash
# E095 (docs/experiments/E095_fcgs_standard_scenes.md): the heads trained on DL3DV's scenes, on the 13 standard scenes (3DGS's public models) at three rates, seeds 0 and 1. Nothing is trained here.
#   1. FCGS as published at each rate: its own coder's bits and the streams that every arm shares (gsclab.fcgs_base_bits; a description beside F0's files);
#   2. the pictures of what FCGS decodes (gsclab.fcgs_rate_quality), once E090's check of the path has been read: "reproduced", or the file ${OUT}/pictures_allowed (a cause written down for a
#      scene that is only close);
#   3. real files of F0 and FM by the codec that writes every arm's (gsclab.fcgs_rapid through gsclab.fcgs_rate_files, codec=rapid; the note's addendum on real files), all 13 scenes at three rates;
#   4. after E093's verdict (configs/fcgs/e094_scenes.yaml, by E094's addendum): the head's files at 4e-4, then those of the arms that E094 leaves out there: the untaught head that learns (`fresh`, H95-S),
#      and `learning` if E094 measures the still head alone (H95-A);
#   5. the head's files at the other two rates, each once E094's queue has trained that head (and made its coordinates, if it learns: two queues never make the same ones).
# Reading back by another process: of the judged arm's seed 0 every file, of the other arms' room, train and playroom.
# One job at a time beside the other queues (gsclab.gpuroom, configs/gpu_order.txt). Resumable: finished runs and scenes are kept. The note's block after every step.
#   scripts/train/tmux_run.sh e095 scripts/train/queue_E095.sh
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e095.json
WAYS=${ROOT}/configs/fcgs/e094_scenes.yaml
OUT=outputs/E095
SMALL=room,train,playroom                     # one scene of each data set, the smaller ones
NEED=4                                        # FCGS's own bits (as E069's test runs)
NEED_PICTURES=3.5                             # bicycle's 6.13 M Gaussians rendered (as E090's)
NEED_BARE=${NEED_BARE:-6}                     # files without a head
NEED_FILES=${NEED_FILES:-9}                   # and with one
NEED_FRESH=${NEED_FRESH:-11}                  # and with one that keeps the decoded rows on the card for its replay
RAM=${RAM:-6}                                 # GB of main memory that must be free (and GSCLAB_RAM_MARGIN beside) before a job starts
CARD_GB=24
FULL=EPADKGL.att                              # E092's full head
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4
export GSCLAB_RAM_MARGIN=5 GSCLAB_RAM_RANK=1   # (what E093's and E094's measurements wait for of the main memory is left to them)
trap 'rm -f "${RESERVATION}"' EXIT
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
stop() { echo "[$(date -u +%FT%T)] E095 $1: stopping"; exit 1; }
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
idle() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --idle > /dev/null 2>&1; }          # no claim while waiting for another experiment
memory() { .venv/bin/python -m gsclab.main_memory room "${RAM}"; }
reserve() {
    until memory && room "$1" && sleep 30 && memory && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
job() {  # need, name, module, config, overrides...: one logged job (gsclab.launch), three attempts (finished scenes are kept)
    local need=$1 name=$2 module=$3 config=$4 attempt; shift 4
    for attempt in 1 2 3; do
        [[ -f "${OUT}/${name}/results.json" ]] && return 0
        reserve "${need}"
        echo "[$(date -u +%FT%T)] E095 ${name} starts (reserved ${need} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${need}") .venv/bin/python -m gsclab.launch --exp E095 --name "${name}" --module "${module}" --config "${config}" --output "${OUT}/${name}" \
            --no-ledger --tags "fcgs,memory,final-head,standard" -- "$@" < /dev/null
        release
    done
    [[ -f "${OUT}/${name}/results.json" ]] || stop "${name} failed three times"
    echo "[$(date -u +%FT%T)] E095 ${name} done"
}
block() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_standard_rates > /dev/null || echo "[$(date -u +%FT%T)] E095: the note's block could not be written"; }
files() {  # need, lambda, the run's folder below files/lmb<lambda>, arm, checkpoint or -, encode or decode, the scenes' names or -
    local folder="files/lmb$2/$3" given=()
    [[ $5 == - ]] || given+=("checkpoint=${ROOT}/$5")
    [[ $7 == - ]] || given+=("scene=$7")
    job "$1" "${folder}/$6" gsclab.fcgs_rate_files "${ROOT}/configs/fcgs/e094_files.yaml" "mode=$6" codec=rapid "arm=$4" "lam=$2" scene_set=standard "files=${ROOT}/${OUT}/${folder}/bin" \
        "written=${ROOT}/${OUT}/${folder}/encode/results.json" "${given[@]}"
}

# ---------------------------------------------------------------- 1. FCGS itself; 2. the pictures
for lam in 0.0004 0.0001 0.0016; do
    job "${NEED}" "base/lmb${lam}" gsclab.fcgs_base_bits "${ROOT}/configs/fcgs/e095.yaml" scene_set=standard "lam=${lam}"
done
pictures() {                                  # may the pictures be measured with this path?
    [[ -f "${OUT}/pictures_allowed" ]] && return 0
    .venv/bin/python - outputs/E090/phase1/uncompressed_30k/verdict.json <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
sys.exit(0 if p.exists() and json.loads(p.read_text())["verdict"] == "reproduced" else 1)
PY
}
quality() { [[ -f "${OUT}/quality/results.json" ]] && return 0; pictures || return 0; job "${NEED_PICTURES}" quality gsclab.fcgs_rate_quality "${ROOT}/configs/fcgs/e094_quality.yaml" scene_set=standard; }
quality

# ---------------------------------------------------------------- 3. the files without a head
for lam in 0.0004 0.0001 0.0016; do
    files "${NEED_BARE}" "${lam}" F0 F0 - encode -
    for seed in 0 1; do
        files "${NEED_BARE}" "${lam}" "FM_seed${seed}" FM "outputs/E069/lmb${lam}/FM_seed${seed}_80k/checkpoint.pt" encode -
    done
    files "${NEED_BARE}" "${lam}" F0 F0 - decode "${SMALL}"
    files "${NEED_BARE}" "${lam}" FM_seed0 FM "outputs/E069/lmb${lam}/FM_seed0_80k/checkpoint.pt" decode "${SMALL}"
done
block

# ---------------------------------------------------------------- 4. and 5. the heads
until [[ -f "${WAYS}" ]]; do idle; sleep 120; quality; done
of_ways() { .venv/bin/python -c "import sys, yaml; w = yaml.safe_load(open(sys.argv[1])); print($1)" "${WAYS}"; }
HEAD=$(of_ways "w['head']") && JUDGED=$(of_ways "w['judged']") && ARMS=$(of_ways "' '.join(w['arms'])") || stop "no head or arms in ${WAYS}"
arm() { .venv/bin/python -m gsclab.analysis.fcgs_standard_rates arms | .venv/bin/python -c "import json, sys; print(json.load(sys.stdin)[sys.argv[1]])" "$1"; }
declare -A arm_of
for way in still learning fresh; do arm_of[${way}]=$(arm "${way}") && [[ -n ${arm_of[${way}]} ]] || stop "no arm ${way}"; done
echo "[$(date -u +%FT%T)] E095 still: ${arm_of[still]}; learning: ${arm_of[learning]}; fresh: ${arm_of[fresh]}; at every rate: ${ARMS}; judged: ${JUDGED}"
trained() {  # lambda, seed: the head's folder
    [[ $1 != 0.0004 ]] && { echo "outputs/E094/stage1/lmb$1/seed$2"; return; }
    [[ ${HEAD} == "${FULL}" ]] && echo "outputs/E092/stage1/R/seed$2" || echo "outputs/E093/head/seed$2"
}
ready() {  # lambda, seed: the head is trained, and another queue has made the coordinates of a head that learns (E093's for its own head, E094's for the heads it trains; should the verdicts leave E092's
           # head with its still arm alone, nobody makes them: then by hand, as `coordinates` in queue_E094r.sh does)
    [[ -f "$(trained "$1" "$2")/results.json" ]] || return 1
    [[ $1 != 0.0004 && " ${ARMS} " != *" learning "* ]] && return 0
    [[ -f "$(trained "$1" "$2")/coordinates.pt" ]]
}
of_head() {  # lambda, seed: its arms' files, written and read back
    local way ckpt scenes
    ckpt="$(trained "$1" "$2")/checkpoint.pt"
    for way in ${ARMS}; do
        files "${NEED_FILES}" "$1" "${way}_seed$2" "E092:R.$(of_ways "w['arms']['${way}']")" "${ckpt}" encode -
        [[ $2 == 0 ]] || continue
        scenes=${SMALL}; [[ ${way} == "${JUDGED}" ]] && scenes=-
        files "${NEED_FILES}" "$1" "${way}_seed0" "E092:R.$(of_ways "w['arms']['${way}']")" "${ckpt}" decode "${scenes}"
    done
    block
}
others() {  # seed: at 4e-4 the arms that E094's list does not hold
    local way ckpt need
    ckpt="$(trained 0.0004 "$1")/checkpoint.pt"
    for way in still learning fresh; do
        [[ " ${ARMS} " == *" ${way} "* ]] && continue
        need=${NEED_FILES}; [[ ${way} == fresh ]] && need=${NEED_FRESH}
        files "${need}" 0.0004 "${way}_seed$1" "E092:R.${arm_of[${way}]}" "${ckpt}" encode -
        [[ $1 == 0 ]] && files "${need}" 0.0004 "${way}_seed0" "E092:R.${arm_of[${way}]}" "${ckpt}" decode "${SMALL}"
    done
    block
}
for run in 0.0004/0 0.0004/1 others/0 others/1 0.0016/0 0.0001/0 0.0016/1 0.0001/1; do
    lam=${run%/*} seed=${run#*/}
    [[ ${lam} == others ]] && { others "${seed}"; continue; }
    until ready "${lam}" "${seed}"; do idle; sleep 120; quality; done
    of_head "${lam}" "${seed}"
done
until [[ -f "${OUT}/quality/results.json" ]]; do idle; sleep 120; quality; done
block
echo "[$(date -u +%FT%T)] E095 done"
