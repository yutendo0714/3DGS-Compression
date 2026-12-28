#!/usr/bin/env bash
# E094's files (docs/experiments/E094_fcgs_combined_rates.md, the addendum of 2026-12-28 on real files): every arm's scenes of FCGS's test list written by one codec, the rapid one (gsclab.fcgs_rapid through
# gsclab.fcgs_rate_files with codec=rapid), at the three rates and with both seeds, and read again by another process. In place of the counted measurement (stage 2 of queue_E094.sh) and of queue_E094f.sh.
#   1. FCGS's released mixture (F0) and FM: they wait for nothing;
#   2. the head's arms, once configs/fcgs/e094_scenes.yaml names them (E093's verdict) and their head is trained (queue_E094.sh; at 4e-4 the head of E093 or E092): the learner's coordinates first;
#   3. reading back: the judged arm's files of seed 0, all of them; of the other arms every tenth of the list (its 1st, 11th, ...), seed 0.
# After every run the note's block (gsclab.analysis.fcgs_rapid_rates). Resumable: finished scenes are kept (as long as the codec's modules stay as they are: a scene's key holds their digests).
#   scripts/train/tmux_run.sh e094r scripts/train/queue_E094r.sh
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e094r.json
WAYS=${ROOT}/configs/fcgs/e094_scenes.yaml    # (written by the addendum's table from E093's verdict)
HEADS=${ROOT}/configs/fcgs/e093.yaml          # (the coordinates are made with the head's own settings)
OUT=outputs/E094
NEED_BARE=${NEED_BARE:-5}                     # GB of the card without a head (FM at 1e-4 on 4.48 M Gaussians: 3.79 GiB allocated, under this cap)
NEED=${NEED:-8}                               # and with one (the learner's graphs keep blocks of their own: E094's check ran its 3.21 M Gaussians, 5.62 GiB allocated, under this cap)
RAM=${RAM:-6}                                 # GB of main memory that must be free (and GSCLAB_RAM_MARGIN beside) before a job starts
CARD_GB=24
FULL=EPADKGL.att                              # E092's full head
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4
export GSCLAB_RAM_MARGIN=5 GSCLAB_RAM_RANK=1  # (the measurements of E092 and E093 go first when both wait for the main memory)
trap 'rm -f "${RESERVATION}"' EXIT
stop() { echo "[$(date -u +%FT%T)] E094 files, $1: stopping"; exit 1; }
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
idle() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --idle > /dev/null 2>&1; }          # no claim while waiting for the heads
memory() { .venv/bin/python -m gsclab.main_memory room "${RAM}"; }
reserve() {
    until memory && room "$1" && sleep 30 && memory && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
of_ways() { .venv/bin/python -c "import sys, yaml; w = yaml.safe_load(open(sys.argv[1])); print($1)" "${WAYS}"; }

files() {  # lambda, the run's folder below rapid/lmb<lambda>, arm, checkpoint or -, encode or decode, scene set, GB
    local lam=$1 name=$2 arm=$3 checkpoint=$4 mode=$5 set=$6 gb=$7 attempt
    local folder="rapid/lmb${lam}/${name}" given=()
    [[ ${checkpoint} == - ]] || given=("checkpoint=${ROOT}/${checkpoint}")
    for attempt in 1 2 3; do
        [[ -f "${OUT}/${folder}/${mode}/results.json" ]] && return 0
        reserve "${gb}"
        echo "[$(date -u +%FT%T)] E094 ${folder} ${mode} starts on ${set} (reserved ${gb} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.launch --exp E094 --name "${folder}/${mode}" --module gsclab.fcgs_rate_files \
            --config "${ROOT}/configs/fcgs/e094_files.yaml" --output "${OUT}/${folder}/${mode}" --no-ledger --tags "fcgs,memory,final-head,rates,files" -- "mode=${mode}" codec=rapid "arm=${arm}" \
            "lam=${lam}" "scene_set=${set}" "files=${ROOT}/${OUT}/${folder}/bin" "written=${ROOT}/${OUT}/${folder}/encode/results.json" "${given[@]}" < /dev/null
        release
    done
    [[ -f "${OUT}/${folder}/${mode}/results.json" ]] || stop "${folder} ${mode} failed three times"
}
table() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_rapid_rates > /dev/null || echo "[$(date -u +%FT%T)] E094: the note's block could not be written"; }

# ---------------------------------------------------------------- 1. without a head
for lam in 0.0004 0.0016 0.0001; do
    files "${lam}" F0 F0 - encode official "${NEED_BARE}"
    for seed in 0 1; do
        files "${lam}" "FM_seed${seed}" FM "outputs/E069/lmb${lam}/FM_seed${seed}_80k/checkpoint.pt" encode official "${NEED_BARE}"
    done
    files "${lam}" F0 F0 - decode official/10 "${NEED_BARE}"
    files "${lam}" FM_seed0 FM "outputs/E069/lmb${lam}/FM_seed0_80k/checkpoint.pt" decode official/10 "${NEED_BARE}"
done
table
echo "[$(date -u +%FT%T)] E094 files without a head done"

# ---------------------------------------------------------------- 2. and 3. the head's arms
until [[ -f "${WAYS}" ]]; do idle; sleep 120; done
HEAD=$(of_ways "w['head']") && JUDGED=$(of_ways "w['judged']") && ARMS=$(of_ways "' '.join(w['arms'])") || stop "no head or arms in ${WAYS}"
echo "[$(date -u +%FT%T)] E094 files of ${HEAD}: ${ARMS}, judged ${JUDGED}"
trained() {  # lambda, seed: the head's folder (E093's own rate: the head that the addendum names)
    [[ $1 != 0.0004 ]] && { echo "${OUT}/stage1/lmb$1/seed$2"; return; }
    [[ ${HEAD} == "${FULL}" ]] && echo "outputs/E092/stage1/R/seed$2" || echo "outputs/E093/head/seed$2"
}
rows_of() { [[ $1 == 0.0004 ]] && echo "outputs/E092/rows/R" || echo "${OUT}/rows/lmb$1/R"; }                    # lambda: its row files
coordinates() {  # lambda, seed: beside its checkpoint, for a learner in white coordinates
    local ckpt="${ROOT}/$(trained "$1" "$2")/checkpoint.pt"
    [[ -f "$(dirname "${ckpt}")/coordinates.pt" ]] && return 0
    reserve "${NEED_BARE}"
    GSCLAB_GPU_FRACTION=$(fraction "${NEED_BARE}") .venv/bin/python -W ignore -m gsclab.fcgs_final "${HEADS}" "data.model_path=${ROOT}/${OUT}/coordinates/lmb$1/seed$2" mode=coordinates "seed=$2" "lam=$1" \
        "arms=${HEAD}" "checkpoint=${ckpt}" "rows_dir=${ROOT}/$(rows_of "$1")/seed$2" slopes=0 damping=0.03
    release
    [[ -f "$(dirname "${ckpt}")/coordinates.pt" ]] || stop "no coordinates for lambda $1, seed $2"
    echo "[$(date -u +%FT%T)] E094 coordinates of lambda $1, seed $2 done"
}
todo=()
for seed in 0 1; do
    for lam in 0.0004 0.0016 0.0001; do todo+=("${lam}/${seed}"); done
done
while [[ ${#todo[@]} -gt 0 ]]; do             # the first rate and seed whose head is trained, until all are done
    left=() took=
    for run in "${todo[@]}"; do
        lam=${run%/*} seed=${run#*/}
        if [[ -n ${took} || ! -f "$(trained "${lam}" "${seed}")/results.json" ]]; then left+=("${run}"); continue; fi
        took=${run}
        for way in ${ARMS}; do
            arm=$(of_ways "w['arms']['${way}']")
            [[ ${arm} == *white=1* ]] && coordinates "${lam}" "${seed}"
            files "${lam}" "${way}_seed${seed}" "E092:R.${arm}" "$(trained "${lam}" "${seed}")/checkpoint.pt" encode official "${NEED}"
            [[ ${seed} == 0 ]] || continue
            set=official/10; [[ ${way} == "${JUDGED}" ]] && set=official
            files "${lam}" "${way}_seed0" "E092:R.${arm}" "$(trained "${lam}" 0)/checkpoint.pt" decode "${set}" "${NEED}"
        done
        table
        echo "[$(date -u +%FT%T)] E094 files, lambda ${lam} seed ${seed} done"
    done
    todo=("${left[@]}")
    [[ -z ${took} ]] && { idle; sleep 120; }
done
echo "[$(date -u +%FT%T)] E094 files done"
