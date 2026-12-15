# E074 phase 2's jobs (docs/experiments/E074_fcgs_geo_context.md, section 第2段, fixed 12-14 12:45), sourced by its
# two lanes (queue_E074c.sh, queue_E074d.sh; bash reads a sourced file whole, so a lane runs the version it started
# with). Both lanes walk the same jobs in the same order: a finished job is skipped, a job another live launcher
# holds is left to it, a job whose input is not there yet (a held-out evaluation before its training run ends)
# waits for a later pass. A pass that could start nothing declares the lane idle (gsclab.gpuroom --idle) and waits
# 10 minutes. The lane sets ROOT, LANE (c or d), RESERVATION and VSTAR before sourcing.
#   training      the 22 new runs (outputs/E074/phase2/lmb<l>/<arm>_seed<s>; G0 and VM at 4e-4, seed 0 are phase
#                 1's G0 and V* runs, the same settings);
#   held-out      E069's FM at each lambda and seed (mode=heldout_fm), then the 24 arms (mode=heldout), every part
#                 of the 100 held-out scenes (outputs/E074/phase2/heldout/lmb<l>/<arm>_seed<s>);
#   decode time   VM against G0, lambda 4e-4, seed 0, the first parts of dev's first 3 scenes, 3 rounds
#                 (outputs/E074/phase2/decode_time).
# One job at a time per lane beside the other queues (gsclab.gpuroom, 4 GB, VD and VR training 5 GB; checked twice
# 30 s apart; capped with GSCLAB_GPU_FRACTION); a job that stops without results is tried once more.
JOBS=scripts/train/E032.jobs.jsonl
CONFIG=${ROOT}/configs/fcgs/e074.yaml
NEED=4
# VD and VR training (2026-12-15): the dictionary's attention runs once per channel group, eight times on V* = G3e's
# query. The first trial ran out of its 4 GB in VD's first step; a step's peak, measured at 4,096, 8,192 and 12,288
# rows, grows linearly with the batch: about 4.2 GiB at 16,384 rows (VM: 3.4 GiB, as phase 1's G3e). Every other
# job (G0 and VM training, the evaluations) keeps phase 1's 4 GB.
DICT_NEED=5
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
LAMBDAS=(0.0004 0.0001 0.0016)
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
idle() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --idle > /dev/null 2>&1; }
reserve() {
    until room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
held() {  # out: another live launcher holds the run (its launch.lock names a live pid)
    local pid
    [[ -f "$1/launch.lock" ]] || return 1
    pid=$(cat "$1/launch.lock" 2>/dev/null)
    [[ -n ${pid} ]] && kill -0 "${pid}" 2>/dev/null
}
phase1_run() {  # arm lam seed: phase 1 trained it (G0 and VM = V* at 4e-4, seed 0)
    [[ $2 == 0.0004 && $3 == 0 && ( $1 == G0 || $1 == VM ) ]]
}
trained_dir() {  # arm lam seed -> the training run's output, relative to ROOT
    if phase1_run "$1" "$2" "$3"; then
        echo "outputs/E074/explore/lmb0.0004/$([[ $1 == G0 ]] && echo G0 || echo "${VSTAR}")_seed0"
    else
        echo "outputs/E074/phase2/lmb$2/$1_seed$3"
    fi
}

RAN=0
job() {  # name, tag, needed file ('' for none), overrides... -> 0 done, 1 failed twice, 2 not now (GB: JOB_NEED or NEED)
    local name=$1 tag=$2 needs=$3 need=${JOB_NEED:-${NEED}}
    shift 3
    local out="outputs/E074/${name}"
    [[ -f "${out}/results.json" ]] && return 0
    [[ -n ${needs} && ! -f ${needs} ]] && return 2
    held "${out}" && return 2
    for attempt in 1 2; do
        reserve "${need}"
        if held "${out}" || [[ -f "${out}/results.json" ]]; then
            release
            break
        fi
        echo "[$(date -u +%FT%T)] E074 ${name} starts (reserved ${need} GB, attempt ${attempt}, queue e074${LANE})"
        RAN=1
        GSCLAB_GPU_FRACTION=$(fraction "${need}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.launch --exp E074 \
            --name "${name}" --module gsclab.fcgs_geo_heldout --config "${CONFIG}" --output "${out}" --no-ledger \
            --tags "fcgs,geo-context,phase2,${tag}" -- "v_star=${VSTAR}" "$@" < /dev/null
        release
        [[ -f "${out}/results.json" ]] && break
    done
    if [[ -f "${out}/results.json" ]]; then
        echo "[$(date -u +%FT%T)] E074 ${name} done (queue e074${LANE})"
        return 0
    fi
    held "${out}" && return 2
    echo "[$(date -u +%FT%T)] E074 ${name} failed twice (queue e074${LANE})"
    return 1
}

phase2() {  # passes over every job until all are done; 1 when a job failed twice
    local pending rc lam seed arm t told=""
    while true; do
        pending=0
        RAN=0
        for seed in 0 1; do for lam in "${LAMBDAS[@]}"; do for arm in VD VR G0 VM; do
            phase1_run "${arm}" "${lam}" "${seed}" && continue
            JOB_NEED=$([[ ${arm} == VD || ${arm} == VR ]] && echo "${DICT_NEED}" || echo "${NEED}")
            job "phase2/lmb${lam}/${arm}_seed${seed}" train "" arm=${arm} lam=${lam} seed=${seed}
            rc=$?; JOB_NEED=""
            [[ ${rc} == 1 ]] && return 1; [[ ${rc} == 2 ]] && pending=$((pending + 1))
        done; done; done
        for seed in 0 1; do for lam in "${LAMBDAS[@]}"; do
            job "phase2/heldout/lmb${lam}/FM_seed${seed}" heldout "" mode=heldout_fm arm=FM lam=${lam} seed=${seed} \
                "checkpoint=${ROOT}/outputs/E069/lmb${lam}/FM_seed${seed}_80k/checkpoint.pt"
            rc=$?; [[ ${rc} == 1 ]] && return 1; [[ ${rc} == 2 ]] && pending=$((pending + 1))
        done; done
        for seed in 0 1; do for lam in "${LAMBDAS[@]}"; do for arm in G0 VM VD VR; do
            t=$(trained_dir "${arm}" "${lam}" "${seed}")
            job "phase2/heldout/lmb${lam}/${arm}_seed${seed}" heldout "${t}/results.json" mode=heldout arm=${arm} \
                lam=${lam} seed=${seed} "checkpoint=${ROOT}/${t}/checkpoint.pt"
            rc=$?; [[ ${rc} == 1 ]] && return 1; [[ ${rc} == 2 ]] && pending=$((pending + 1))
        done; done; done
        job "phase2/decode_time" decode-time "" mode=decode_time arm=VM lam=0.0004 seed=0 dev_scenes=3 repeats=3 \
            "checkpoint=${ROOT}/$(trained_dir VM 0.0004 0)/checkpoint.pt" \
            "reference_checkpoint=${ROOT}/$(trained_dir G0 0.0004 0)/checkpoint.pt"
        rc=$?; [[ ${rc} == 1 ]] && return 1; [[ ${rc} == 2 ]] && pending=$((pending + 1))
        [[ ${pending} == 0 ]] && return 0
        if [[ ${RAN} == 0 ]]; then
            [[ -z ${told} ]] && echo "[$(date -u +%FT%T)] E074 phase 2: ${pending} jobs held by the other lane or waiting for their training (queue e074${LANE})" && told=1
            idle
            sleep 600
        else
            told=""
        fi
    done
}
