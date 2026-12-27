#!/usr/bin/env bash
# E095 (docs/experiments/E095_fcgs_standard_scenes.md): the heads trained on DL3DV's scenes, on the 13 standard scenes (3DGS's public models) at three rates, seeds 0 and 1. Nothing is trained here.
#   1. FCGS as published at each rate: its own coder's bits and the streams that every arm shares (gsclab.fcgs_base_bits);
#   2. the pictures of what FCGS decodes (gsclab.fcgs_rate_quality), once E090's check of the path has been read: "reproduced", or the file ${OUT}/pictures_allowed (a cause written down for a
#      scene that is only close);
#   3. after E093's verdict (configs/fcgs/e094_scenes.yaml, by E094's addendum): the still and the learning head at 4e-4, and the untaught head, on every row, with the coder's bits;
#   4. the other two rates, each after E094 has measured its own scenes with that rate's head (so that two queues never make the same coordinates);
#   5. real files of the judged arm: room, train and playroom, written by one process and read back by another.
# One job at a time beside the other queues (gsclab.gpuroom, configs/gpu_order.txt). Resumable: finished runs and scenes are kept. The note's block after every step.
#   scripts/train/tmux_run.sh e095 scripts/train/queue_E095.sh
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e095.json
CONFIG=${ROOT}/configs/fcgs/e093.yaml         # (the arms' measurement reads what E093's and E094's reads)
WAYS=${ROOT}/configs/fcgs/e094_scenes.yaml
OUT=outputs/E095
NEED=4                                        # the scenes (as E093's and E094's) and FCGS's own bits (as E069's test runs)
NEED_PICTURES=3.5                             # bicycle's 6.13 M Gaussians rendered (as E090's)
NEED_CODEC=4.5                                # the quick codec (as E093's round trip)
RAM=6                                         # GB of main memory that must be free (and GSCLAB_RAM_MARGIN beside) before a job starts; each scene then asks for its own part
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

# ---------------------------------------------------------------- 3. and 4. the heads
until [[ -f "${WAYS}" ]]; do idle; sleep 120; quality; done
HEAD=$(.venv/bin/python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['head'])" "${WAYS}") || stop "no head in ${WAYS}"
JUDGED=$(.venv/bin/python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['judged'])" "${WAYS}") || stop "no judged arm in ${WAYS}"
arm() { .venv/bin/python -m gsclab.analysis.fcgs_standard_rates arms | .venv/bin/python -c "import json, sys; print(json.load(sys.stdin)[sys.argv[1]])" "$1"; }
STILL=$(arm still) && LEARNING=$(arm learning) && FRESH=$(arm fresh) || stop "no arms"
echo "[$(date -u +%FT%T)] E095 still: ${STILL}; learning: ${LEARNING}; fresh: ${FRESH}; judged: ${JUDGED}"
trained() {  # lambda, seed: the head's folder
    [[ $1 != 0.0004 ]] && { echo "outputs/E094/stage1/lmb$1/seed$2"; return; }
    [[ ${HEAD} == "${FULL}" ]] && echo "outputs/E092/stage1/R/seed$2" || echo "outputs/E093/head/seed$2"
}
rows_of() { [[ $1 == 0.0004 ]] && echo "outputs/E092/rows/R" || echo "outputs/E094/rows/lmb$1/R"; }
ready() {  # lambda, seed: the head is trained, and E093 or E094 has measured its own scenes with it
    [[ -f "$(trained "$1" "$2")/results.json" ]] || return 1
    [[ $1 == 0.0004 ]] && { [[ -f "outputs/E093/scenes/seed$2/results.json" ]]; return; }
    [[ -f "outputs/E094/stage2/lmb$1/seed$2/results.json" ]]
}
coordinates() {  # lambda, seed: beside its checkpoint, if no other queue has made them
    local ckpt="${ROOT}/$(trained "$1" "$2")/checkpoint.pt"
    [[ -f "$(dirname "${ckpt}")/coordinates.pt" ]] && return 0
    reserve "${NEED}"
    GSCLAB_GPU_FRACTION=$(fraction "${NEED}") .venv/bin/python -W ignore -m gsclab.fcgs_final "${CONFIG}" "data.model_path=${ROOT}/${OUT}/coordinates/lmb$1/seed$2" mode=coordinates "seed=$2" "lam=$1" \
        "arms=${HEAD}" "checkpoint=${ckpt}" "rows_dir=${ROOT}/$(rows_of "$1")/seed$2" slopes=0 damping=0.03
    release
    [[ -f "$(dirname "${ckpt}")/coordinates.pt" ]] || stop "no coordinates for lambda $1, seed $2"
}
scenes() {  # name, lambda, seed, arms
    job "${NEED}" "$1" gsclab.fcgs_final "${CONFIG}" mode=scenes scene_set=standard "seed=$3" "lam=$2" memory=R "arms=$4" "coded=R,$4" share=0 "checkpoint=${ROOT}/$(trained "$2" "$3")/checkpoint.pt"
    block
}
for run in 0.0004/0 fresh/0 0.0004/1 fresh/1 0.0016/0 0.0001/0 0.0016/1 0.0001/1; do
    lam=${run%/*} seed=${run#*/}
    if [[ ${lam} == fresh ]]; then
        scenes "fresh/seed${seed}" 0.0004 "${seed}" "${FRESH}"
        continue
    fi
    until ready "${lam}" "${seed}"; do idle; sleep 120; quality; done
    coordinates "${lam}" "${seed}"
    scenes "scenes/lmb${lam}/seed${seed}" "${lam}" "${seed}" "${STILL},${LEARNING}"
done
quality

# ---------------------------------------------------------------- 5. real files of the judged arm, seed 0
[[ ${JUDGED} == learning ]] && ARM=${LEARNING} || ARM=${STILL}
for lam in 0.0004 0.0001 0.0016; do
    ckpt="${ROOT}/$(trained "${lam}" 0)/checkpoint.pt"
    for mode in encode decode; do
        job "${NEED_CODEC}" "files/lmb${lam}/${mode}" gsclab.fcgs_rate_files "${ROOT}/configs/fcgs/e094_files.yaml" "mode=${mode}" "arm=E092:R.${ARM}" "checkpoint=${ckpt}" scene_set=standard \
            scene=room,train,playroom "files=${ROOT}/${OUT}/files/lmb${lam}/bin" "written=${ROOT}/${OUT}/files/lmb${lam}/encode/results.json"
    done
done
block
until [[ -f "${OUT}/quality/results.json" ]]; do idle; sleep 120; quality; done
block
echo "[$(date -u +%FT%T)] E095 done"
