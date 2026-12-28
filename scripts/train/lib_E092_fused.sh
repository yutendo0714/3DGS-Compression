# E092's stages, shared by its two queues (sourced by queue_E092.sh and queue_E092b.sh from the repository's root, with QUEUE set).
# configs/fcgs/e092.yaml, per seed and memory (R: the full head and nine arms; Rp: the full head over the part's earlier stages only; M: E084's own mixture, which needs no training here).
# The modules: gsclab.fcgs_combined_train until 2026-12-28 (seed 0's trainings, M, and seed 0's first scenes); since then the same calculations in fused kernels, gsclab.fcgs_fused_train and
# gsclab.fcgs_fused (the note's addendum of that day). A training goes on with the module that began it; of a set the fused kernels take the scenes that the plain ones have not finished, in a folder
# of their own (stage2_fused), and gsclab.analysis.scenes_joined writes the result. The sets that the fused kernels measure from their first scene are cut in two halves (the odd and the even
# scenes), so that both lanes can work on one: R's seed 1 is what E094 waits for.
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/${QUEUE}.json
CONFIG=${ROOT}/configs/fcgs/e092.yaml
TRAINER=gsclab.fcgs_fused_train
MODULE=gsclab.fcgs_fused
GUEST=scripts/analysis/hand_probes/ops/patient_run_ranked.sh
OUT=outputs/E092
FAILED=${OUT}/stage1/failed                   # the trainings gave up
NEED_TRAIN=2.0
NEED=3                                        # (dev's scene with the largest share of fea rows, 2.35 M Gaussians, nine arms: passes under 2.6)
CARD_GB=24
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4        # (as queue_E092_rows.sh: freed tensors leave the RAM)
export GUARD_READINGS=10 AFTER_KILL=again     # (of the trainings: when the card is too full, the hand probes are stopped before them)
export OMP_WAIT_POLICY=PASSIVE GSCLAB_RAM_MARGIN=5            # (a scene is read once the main memory has room for it and 5 GB beside: gsclab.main_memory)
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
stop() { echo "[$(date -u +%FT%T)] E092 $1: stopping"; rm -f "${RESERVATION}"; exit 1; }
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
idle() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --idle > /dev/null 2>&1; }          # no claim while waiting for a training
reserve() {
    until room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
of() { .venv/bin/python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['runs'][sys.argv[2]][sys.argv[3]])" "${CONFIG}" "$1" "$2"; }   # memory, key
ARMS_R=$(of R arms) && ARMS_Rp=$(of Rp arms) || stop "no arms in the config"
ARMS_M=""                                     # E084's own mixture only
FULL=${ARMS_R%%,*}                            # the full head is R's first arm

# ---------------------------------------------------------------- 1. the arms trained side by side, after their row files (queue_E092_rows.sh)
rows() {  # seed: wait for its marks
    until [[ -f "${OUT}/rows/seed$1.dev.complete" && -f "${OUT}/rows/seed$1.train.complete" ]]; do sleep 60; done
}
arms() {  # memory, seed
    local out="${OUT}/stage1/$1/seed$2" names=ARMS_$1 attempt module=${TRAINER}
    [[ -f "${out}/launch.json" ]] && module=$(.venv/bin/python -c "import json, sys; print(json.load(open(sys.argv[1]))['module'])" "${out}/launch.json")
    for attempt in 1 2 3 4 5 6; do            # (it goes on from its last save: a kill by the card's guard costs minutes)
        [[ -f "${out}/results.json" ]] && return 0
        echo "[$(date -u +%FT%T)] E092 stage 1 $1 seed $2 (attempt ${attempt}, ${module})"
        GSCLAB_GPU_FRACTION=$(fraction "${NEED_TRAIN}") "${GUEST}" e092_guest "${NEED_TRAIN}" 120 .venv/bin/python -m gsclab.launch \
            --exp E092 --name "stage1/$1/seed$2" --module "${module}" --config "${CONFIG}" --output "${out}" --no-ledger \
            --tags "fcgs,memory,combined-head,stage1" -- mode=train "seed=$2" "memory=$1" "arms=${!names}" "rows_dir=${ROOT}/${OUT}/rows/$1" give_way=e092_guest
    done
    [[ -f "${out}/results.json" ]]
}
trainings() {                                 # (R of both seeds first: E094's scenes wait for its measurements, for Rp's nothing does)
    local run memory seed
    rm -f "${FAILED}"
    for run in R/0 R/1 Rp/0 Rp/1; do
        memory=${run%/*} seed=${run#*/}
        rows "${seed}"
        arms "${memory}" "${seed}" || { echo "[$(date -u +%FT%T)] E092 stage 1: ${memory} seed ${seed} failed six times"; date -u +%FT%T > "${FAILED}"; return 1; }
        echo "[$(date -u +%FT%T)] E092 stage 1 ${memory} seed ${seed} done"
        .venv/bin/python -m gsclab.analysis.fcgs_combined_head
    done
}

# ---------------------------------------------------------------- 2. the held-out scenes (heldout100f), by up to two lanes
codec() {                                     # first: the full head's file, written in one process and decoded in another (the first 200,000 Gaussians of dev's first scene)
    local folder=${OUT}/stage2/codec ckpt=${OUT}/stage1/R/seed0/checkpoint.pt ply
    local lock
    exec {lock}> /tmp/gsclab_e092_codec.lock  # (both lanes may come here at once: the second waits, then finds it checked)
    flock "${lock}"
    [[ -f "${folder}/checked" ]] && { exec {lock}>&-; return 0; }
    mkdir -p "${folder}"
    ply=$(CUDA_VISIBLE_DEVICES= .venv/bin/python -c "from gsclab.fcgs_train import splits; print(splits()['dev'][0])")
    reserve "${NEED}"
    .venv/bin/python -W ignore -m gsclab.fcgs_codec encode "${ply}" "${folder}/scene.bin" --arm "E092:R.${FULL}" --checkpoint "${ckpt}" \
        --rows 200000 --parts 1 \
        && .venv/bin/python -W ignore -m gsclab.fcgs_codec decode "${folder}/scene.bin" "${folder}/decoded.pt" --checkpoint "${ckpt}"
    release
    .venv/bin/python -m gsclab.fcgs_codec check "${folder}/scene.bin" "${folder}/decoded.pt" || stop "the file does not decode exactly"
    date -u +%FT%T > "${folder}/checked"
    exec {lock}>&-
    echo "[$(date -u +%FT%T)] E092 the file of ${FULL} decodes exactly in another process"
}
measured() { [[ -f "$1/scenes.jsonl" ]] && wc -l < "$1/scenes.jsonl" || echo 0; }          # folder: how many of the set's scenes the plain kernels had finished in it (2026-12-28; whole lines)
join() {                                      # folder, set, the folder(s) of the fused kernels: the result that the analyses read
    .venv/bin/python -m gsclab.analysis.scenes_joined "$1" "$2" $([[ -f "$1/scenes.jsonl" ]] && echo "$1") "${@:3}"
}
halves() {  # memory, seed: the result of a set that was measured in two halves, once both are there (0: it is written, or a half is still missing)
    local out="${OUT}/stage2/$1/seed$2" fast="${OUT}/stage2_fused/$1/seed$2" lock rc=0
    [[ -f "${fast}a/results.json" && -f "${fast}b/results.json" ]] || return 0
    exec {lock}> /tmp/gsclab_e092_join.lock   # (both lanes may come here at once)
    flock "${lock}"
    [[ -f "${out}/results.json" ]] || join "${out}" heldout100f "${fast}a" "${fast}b" || rc=1
    exec {lock}>&-
    return "${rc}"
}
scenes() {  # memory, seed, half ("a": the odd scenes, "b": the even ones, "": all that the plain kernels have not finished): FM, the memory and its arms (the full head on every row, the others on
            # one coder file in four), with the coder's bits
    local memory=$1 seed=$2 half=${3:-} attempt
    local out="${OUT}/stage2/${memory}/seed${seed}" fast="${OUT}/stage2_fused/${memory}/seed${seed}${half}" names=ARMS_${memory} kept places
    kept=$(measured "${out}")
    case ${half} in a) places=$(seq -s+ 1 2 99) ;; b) places=$(seq -s+ 2 2 100) ;; *) places=$((kept + 1)) ;; esac
    [[ -n ${half} && ${kept} -gt 0 ]] && stop "stage 2: ${memory} seed ${seed} was begun as a whole; it is not to be cut in halves"
    local extra=("arms=${!names}" "coded=${memory}${!names:+,${!names}}")
    [[ ${memory} == M ]] && extra+=(share=0) \
        || extra+=("everywhere=$(of "${memory}" everywhere)" "checkpoint=${ROOT}/${OUT}/stage1/${memory}/seed${seed}/checkpoint.pt")
    for attempt in 1 2 3; do                  # (finished scenes are kept)
        [[ -f "${out}/results.json" || -f "${fast}/results.json" ]] && break
        reserve "${NEED}"
        echo "[$(date -u +%FT%T)] E092 stage 2 ${memory} seed ${seed}${half} starts after ${kept} scenes (reserved ${NEED} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${NEED}") .venv/bin/python -m gsclab.launch --exp E092 --name "stage2_fused/${memory}/seed${seed}${half}" --module "${MODULE}" --config "${CONFIG}" \
            --output "${fast}" --no-ledger --tags "fcgs,memory,combined-head,stage2" -- mode=scenes "seed=${seed}" "memory=${memory}" \
            "scene_set=heldout100f@${places}" "${extra[@]}" < /dev/null
        release
    done
    if [[ -n ${half} ]]; then
        [[ -f "${fast}/results.json" ]] || stop "stage 2: ${memory} seed ${seed}${half} failed three times"
        halves "${memory}" "${seed}" || stop "stage 2: the halves of ${memory} seed ${seed} do not fit together"
    else
        [[ -f "${out}/results.json" ]] || join "${out}" heldout100f "${fast}" || stop "stage 2: ${memory} seed ${seed} failed three times"
    fi
    echo "[$(date -u +%FT%T)] E092 stage 2 ${memory} seed ${seed}${half} done"
}
ready() { [[ $1 == M || -f "${OUT}/stage1/$1/seed$2/results.json" ]]; }
lane() {                                      # the first run (or half of one) of the list that is trained, not measured and not taken by the other lane, until all are measured
    local run memory seed half left took fd
    while :; do
        left=0 took=0
        for run in R/0 R/1a R/1b M/0 M/1 Rp/0a Rp/0b Rp/1a Rp/1b; do
            memory=${run%/*} seed=${run#*/} half=
            [[ ${#seed} -eq 2 ]] && half=${seed:1} seed=${seed:0:1}
            [[ -f "${OUT}/stage2/${memory}/seed${seed}/results.json" ]] && continue
            left=1
            ready "${memory}" "${seed}" || continue
            if [[ -n ${half} && -f "${OUT}/stage2_fused/${memory}/seed${seed}${half}/results.json" ]]; then       # (this half is there; the other one, or their joining, is not)
                halves "${memory}" "${seed}" || stop "stage 2: the halves of ${memory} seed ${seed} do not fit together"
                continue
            fi
            exec {fd}> "/tmp/gsclab_e092_${memory}_${seed}${half}.lock"
            if flock -n "${fd}"; then
                [[ ${memory} == R ]] && codec
                scenes "${memory}" "${seed}" "${half}"
                took=1
            fi
            exec {fd}>&-
            [[ ${took} -eq 1 ]] && break
        done
        [[ ${left} -eq 0 ]] && return 0
        [[ ${took} -eq 1 ]] && continue
        [[ -f "${FAILED}" ]] && stop "stage 2: the trainings gave up"
        idle
        sleep 120
    done
}
