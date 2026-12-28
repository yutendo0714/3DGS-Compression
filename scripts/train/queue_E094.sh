#!/usr/bin/env bash
# E094 (docs/experiments/E094_fcgs_combined_rates.md and its addendum of 2026-12-27): E093's final head at the three rates whose FM E069 trained, on FCGS's own test list (100 scenes), seeds 0 and 1:
#   0. the row files of lambda 16e-4 and 1e-4: queue_E094_rows.sh, beside this queue;
#   1. the head trained at these two rates as E093 trained it at 4e-4 (gsclab.fcgs_refined_train's steps in fused kernels, gsclab.fcgs_fused_train, with the very same config), in the form that E093's rule picked, and E092's full head beside it on
#      the same batches (the way back if H93-H fails). Lambda 4e-4 has its heads: outputs/E093/head/seed<s>, outputs/E092/stage1/R/seed<s>. A guest beside the queues;
#   2. the coordinates that the learner takes its steps in, per rate and seed, from that rate's row files (gsclab.fcgs_final mode=coordinates), beside each checkpoint;
#   3. beside the trainings, the 100 scenes on every row (gsclab.fcgs_fused): FM and the arms, ideal bits and the coder's, a run per rate and seed as soon as its head is trained. Which arms: `arms` of
#      configs/fcgs/e094_scenes.yaml, written by the addendum's table from E093's verdict; the scenes wait for it. It reserves its room as every queue (configs/gpu_order.txt).
# Resumable: finished trainings and scenes are kept. The files of the quick coder and the pictures' quality are measured by scripts of their own.
# Since the addendum of 2026-12-28 on real files, the sizes come from the files of queue_E094r.sh: this queue trains the heads (step 1) and no more. `scenes` (or "train scenes") as its first argument
# brings steps 2 and 3 back, the measurement as it was registered: for the case that the addendum's check of the two against each other fails.
#   scripts/train/tmux_run.sh e094 scripts/train/queue_E094.sh [steps]
set -uo pipefail
STEPS=${1:-train}
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e094.json
CONFIG=${ROOT}/configs/fcgs/e093.yaml         # (the head's training at 4e-4 used it; a training goes on after a pause only with the very same config)
WAYS=${ROOT}/configs/fcgs/e094_scenes.yaml
GUEST=scripts/analysis/hand_probes/ops/patient_run_ranked.sh
OUT=outputs/E094
FAILED=${OUT}/stage1/failed                   # the trainings gave up
NEED_TRAIN=2.0
NEED=4                                        # as E093's scenes (queue_E093.sh)
RAM=6                                         # GB of main memory that must be free (and GSCLAB_RAM_MARGIN beside) before the scenes start; each scene then asks for its own part
RAM_TRAIN=13                                  # what a training holds: claimed before it starts, so that nobody counts on it while the training fills its buffer or starts again
CARD_GB=24
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4        # (as queue_E092_rows.sh: freed tensors leave the RAM)
export GSCLAB_RAM_MARGIN=5                    # (a scene is read once the main memory has room for it and 5 GB beside: gsclab.main_memory)
export GSCLAB_RAM_RANK=1                       # (E093's measurements go first when both wait for the main memory)
export GUARD_READINGS=9 AFTER_KILL=again
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
stop() { echo "[$(date -u +%FT%T)] E094 $1: stopping"; rm -f "${RESERVATION}"; exit 1; }
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
idle() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --idle > /dev/null 2>&1; }          # no claim while waiting for a training
memory() { .venv/bin/python -m gsclab.main_memory room "${RAM}"; }                               # (what other jobs have claimed counted off)
reserve() {
    until memory && room "$1" && sleep 30 && memory && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
until [[ -f outputs/E093/head/seed0/results.json ]]; do sleep 120; done                          # the form of the head is E093's choice on seed 0
FORM=$(.venv/bin/python -c "from gsclab.analysis.fcgs_learning_head import chosen_form; print(chosen_form())") || stop "no form of the head"
FULL=EPADKGL.att                              # E092's full head

# ---------------------------------------------------------------- 1. the heads at the two other rates (after their row files)
train() {  # lambda, seed
    local out="${OUT}/stage1/lmb$1/seed$2" rows="${OUT}/rows/lmb$1" attempt
    until [[ -f "${rows}/seed$2.dev.complete" && -f "${rows}/seed$2.train.complete" ]]; do sleep 60; done
    for attempt in 1 2 3 4 5 6; do            # (it goes on from its last save)
        [[ -f "${out}/results.json" ]] && return 0
        .venv/bin/python -m gsclab.main_memory wait "${BASHPID}" "${RAM_TRAIN}" "E094's training, lambda $1 seed $2,"
        echo "[$(date -u +%FT%T)] E094 stage 1 lambda $1 seed $2 (attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${NEED_TRAIN}") "${GUEST}" e094_guest "${NEED_TRAIN}" 120 .venv/bin/python -m gsclab.launch \
            --exp E094 --name "stage1/lmb$1/seed$2" --module gsclab.fcgs_fused_train --config "${CONFIG}" --output "${out}" --no-ledger \
            --tags "fcgs,memory,final-head,rates,stage1" -- mode=train "seed=$2" "lam=$1" memory=R "arms=${FORM},${FULL}" "rows_dir=${ROOT}/${rows}/R" give_way=e094_guest
    done
    [[ -f "${out}/results.json" ]]
}
trainings() {
    local seed lam
    rm -f "${FAILED}"
    for seed in 0 1; do
        for lam in 0.0016 0.0001; do
            train "${lam}" "${seed}" || { echo "[$(date -u +%FT%T)] E094 stage 1: lambda ${lam} seed ${seed} failed six times"; mkdir -p "${OUT}/stage1"; date -u +%FT%T > "${FAILED}"; return 1; }
            echo "[$(date -u +%FT%T)] E094 stage 1 lambda ${lam} seed ${seed} done"
            .venv/bin/python -m gsclab.main_memory drop "${BASHPID}"
        done
    done
}

# ---------------------------------------------------------------- 2. and 3. FCGS's test list
trained() {  # lambda, seed: the head's folder (E093's own rate: the head that the addendum names)
    [[ $1 != 0.0004 ]] && { echo "${OUT}/stage1/lmb$1/seed$2"; return; }
    [[ ${HEAD} == "${FULL}" ]] && echo "outputs/E092/stage1/R/seed$2" || echo "outputs/E093/head/seed$2"
}
rows_of() { [[ $1 == 0.0004 ]] && echo "outputs/E092/rows/R" || echo "${OUT}/rows/lmb$1/R"; }                    # lambda: its row files
coordinates() {  # lambda, seed: beside its checkpoint, for a learner in white coordinates
    local ckpt="${ROOT}/$(trained "$1" "$2")/checkpoint.pt"
    [[ ${ARMS} != *white=1* || -f "$(dirname "${ckpt}")/coordinates.pt" ]] && return 0
    reserve "${NEED}"
    GSCLAB_GPU_FRACTION=$(fraction "${NEED}") .venv/bin/python -W ignore -m gsclab.fcgs_final "${CONFIG}" "data.model_path=${ROOT}/${OUT}/coordinates/lmb$1/seed$2" mode=coordinates "seed=$2" "lam=$1" \
        "arms=${HEAD}" "checkpoint=${ckpt}" "rows_dir=${ROOT}/$(rows_of "$1")/seed$2" slopes=0 damping=0.03
    release
    [[ -f "$(dirname "${ckpt}")/coordinates.pt" ]] || stop "no coordinates for lambda $1, seed $2"
    echo "[$(date -u +%FT%T)] E094 coordinates of lambda $1, seed $2 done"
}
scenes() {  # lambda, seed
    local lam=$1 seed=$2 attempt
    local out="${OUT}/stage2/lmb${lam}/seed${seed}"
    coordinates "${lam}" "${seed}"
    for attempt in 1 2 3; do                  # (finished scenes are kept)
        [[ -f "${out}/results.json" ]] && break
        reserve "${NEED}"
        echo "[$(date -u +%FT%T)] E094 stage 2 lambda ${lam} seed ${seed} starts (reserved ${NEED} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${NEED}") .venv/bin/python -m gsclab.launch --exp E094 --name "stage2/lmb${lam}/seed${seed}" --module gsclab.fcgs_fused --config "${CONFIG}" \
            --output "${out}" --no-ledger --tags "fcgs,memory,final-head,rates,stage2" -- mode=scenes "seed=${seed}" "lam=${lam}" memory=R \
            scene_set=official "arms=${ARMS}" "coded=R,${ARMS}" share=0 "checkpoint=${ROOT}/$(trained "${lam}" "${seed}")/checkpoint.pt" < /dev/null
        release
    done
    [[ -f "${out}/results.json" ]] || stop "stage 2: lambda ${lam} seed ${seed} failed three times"
    echo "[$(date -u +%FT%T)] E094 stage 2 lambda ${lam} seed ${seed} done"
}
lane() {                                      # the first rate and seed that is trained and not measured, until all are measured
    local run lam seed left took
    until [[ -f "${WAYS}" ]]; do idle; sleep 120; done
    HEAD=$(.venv/bin/python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['head'])" "${WAYS}") || stop "no head in ${WAYS}"
    ARMS=$(.venv/bin/python -c "import sys, yaml; print(','.join(yaml.safe_load(open(sys.argv[1]))['arms'].values()))" "${WAYS}") || stop "no arms in ${WAYS}"
    echo "[$(date -u +%FT%T)] E094 head ${HEAD}; arms ${ARMS}"
    while :; do
        left=0 took=0
        for run in 0.0004/0 0.0016/0 0.0001/0 0.0004/1 0.0016/1 0.0001/1; do
            lam=${run%/*} seed=${run#*/}
            [[ -f "${OUT}/stage2/lmb${lam}/seed${seed}/results.json" ]] && continue
            left=1
            [[ -f "$(trained "${lam}" "${seed}")/results.json" ]] || continue
            scenes "${lam}" "${seed}"
            took=1
            break
        done
        [[ ${left} -eq 0 ]] && return 0
        [[ ${took} -eq 1 ]] && continue
        [[ -f "${FAILED}" ]] && stop "stage 2: the trainings gave up"
        idle
        sleep 120
    done
}
echo "[$(date -u +%FT%T)] E094 trains ${FORM} and ${FULL}"
LANE=0
[[ ${STEPS} == *train* ]] && trainings &
TRAININGS=$!
trap 'rm -f "${RESERVATION}"; kill "${TRAININGS}" 2>/dev/null' EXIT
[[ ${STEPS} == *scenes* ]] && { ( lane ); LANE=$?; }              # (a failed evaluation does not stop the trainings)
wait "${TRAININGS}"
[[ ${LANE} -eq 0 ]] || stop "the lane of stage 2 failed"
echo "[$(date -u +%FT%T)] E094 done"
