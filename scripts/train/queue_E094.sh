#!/usr/bin/env bash
# E094 (docs/experiments/E094_fcgs_combined_rates.md): E092's full head at the three rates whose FM E069 trained, on FCGS's own test list (100 scenes).
# gsclab.fcgs_combined_train with configs/fcgs/e092.yaml, the memory R, the one arm EPADKGL.att, seeds 0 and 1:
#   0. the row files of lambda 16e-4 and 1e-4: queue_E094_rows.sh, beside this queue;
#   1. the head trained at these two rates (lambda 4e-4 is E092's own head: outputs/E092/stage1/R/seed<s>): a guest beside the queues
#      (ops/patient_run_ranked.sh);
#   2. beside the trainings, the 100 scenes, every row: FM and the head, ideal bits and the coder's, a run per rate and seed, as soon as its head is
#      trained. It reserves its room as every queue (gsclab.gpuroom), after E092's own evaluations (configs/gpu_order.txt).
# Resumable: finished trainings and scenes are kept. The files of the fast coder and the pictures' quality are measured by scripts of their own.
#   scripts/train/tmux_run.sh e094 scripts/train/queue_E094.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e094.json
CONFIG=${ROOT}/configs/fcgs/e092.yaml
MODULE=gsclab.fcgs_combined_train
GUEST=scripts/analysis/hand_probes/ops/patient_run_ranked.sh
OUT=outputs/E094
FAILED=${OUT}/stage1/failed                   # the trainings gave up
ARM=EPADKGL.att
NEED_TRAIN=2.0
NEED=3                                        # (dev's scene with the largest share of fea rows, 2.35 M Gaussians, nine arms: passes under 2.6)
CARD_GB=24
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4        # (as queue_E092_rows.sh: freed tensors leave the RAM)
export GUARD_READINGS=10 AFTER_KILL=again
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
stop() { echo "[$(date -u +%FT%T)] E094 $1: stopping"; rm -f "${RESERVATION}"; exit 1; }
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
idle() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --idle > /dev/null 2>&1; }          # no claim while waiting for a training
reserve() {
    until room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
grep -q "@@STEPS@@" "${CONFIG}" && stop "E092's steps are not fixed yet"

# ---------------------------------------------------------------- 1. the head at the two other rates (after their row files)
train() {  # lambda, seed
    local out="${OUT}/stage1/lmb$1/seed$2" rows="${OUT}/rows/lmb$1" attempt
    until [[ -f "${rows}/seed$2.dev.complete" && -f "${rows}/seed$2.train.complete" ]]; do sleep 60; done
    for attempt in 1 2 3 4 5 6; do            # (it goes on from its last save)
        [[ -f "${out}/results.json" ]] && return 0
        echo "[$(date -u +%FT%T)] E094 stage 1 lambda $1 seed $2 (attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${NEED_TRAIN}") "${GUEST}" e094_guest "${NEED_TRAIN}" 120 .venv/bin/python -m gsclab.launch \
            --exp E094 --name "stage1/lmb$1/seed$2" --module "${MODULE}" --config "${CONFIG}" --output "${out}" --no-ledger \
            --tags "fcgs,memory,combined-head,rates,stage1" -- mode=train "seed=$2" "lam=$1" memory=R "arms=${ARM}" "rows_dir=${ROOT}/${rows}/R" give_way=e094_guest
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
        done
    done
}

# ---------------------------------------------------------------- 2. FCGS's test list
trained() { [[ $1 == 0.0004 ]] && echo "outputs/E092/stage1/R/seed$2" || echo "${OUT}/stage1/lmb$1/seed$2"; }      # lambda, seed: the head's folder
scenes() {  # lambda, seed
    local lam=$1 seed=$2 attempt
    local out="${OUT}/stage2/lmb${lam}/seed${seed}"
    for attempt in 1 2 3; do                  # (finished scenes are kept)
        [[ -f "${out}/results.json" ]] && break
        reserve "${NEED}"
        echo "[$(date -u +%FT%T)] E094 stage 2 lambda ${lam} seed ${seed} starts (reserved ${NEED} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${NEED}") .venv/bin/python -m gsclab.launch --exp E094 --name "stage2/lmb${lam}/seed${seed}" --module "${MODULE}" --config "${CONFIG}" \
            --output "${out}" --no-ledger --tags "fcgs,memory,combined-head,rates,stage2" -- mode=scenes "seed=${seed}" "lam=${lam}" memory=R \
            scene_set=official "arms=${ARM}" "coded=R,${ARM}" share=0 everywhere= "checkpoint=${ROOT}/$(trained "${lam}" "${seed}")/checkpoint.pt" < /dev/null
        release
    done
    [[ -f "${out}/results.json" ]] || stop "stage 2: lambda ${lam} seed ${seed} failed three times"
    echo "[$(date -u +%FT%T)] E094 stage 2 lambda ${lam} seed ${seed} done"
}
lane() {                                      # the first rate and seed that is trained and not measured, until all are measured
    local run lam seed left took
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
trainings &
TRAININGS=$!
trap 'rm -f "${RESERVATION}"; kill "${TRAININGS}" 2>/dev/null' EXIT
( lane )                                      # (a failed evaluation does not stop the trainings)
LANE=$?
wait "${TRAININGS}"
[[ ${LANE} -eq 0 ]] || stop "the lane of stage 2 failed"
echo "[$(date -u +%FT%T)] E094 done"
