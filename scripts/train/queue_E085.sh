#!/usr/bin/env bash
# E085 (docs/experiments/E085_fcgs_scene_memory.md): E084's learnt memory with the scene's earlier parts as candidates
# too (gsclab.fcgs_scene_memory, configs/fcgs/e085.yaml), on E069's FM (frozen), lambda 4e-4, seeds 0 and 1:
#   1. the trial (outputs/E085/_trial, unlogged, used for nothing else): S for 300 steps at the full batch and full
#      parts (the curve on part 1 of dev's first scene with more than one part); E084's M (seed 0, 20,000 steps) on
#      that scene, every part, variants M and MS (M's bits must be E084's final evaluation's, MS's the hand probe's
#      cross bits); the trial's S on that scene with the coder; the decode check of the trial's S on two parts of
#      200,000 rows;
#   2. E084's budget check (its M seed 0 at 20,000 and 40,000 steps) gives the steps;
#   3. phase 1 (dev; descriptive, it does not decide phase 2): S seeds 0 and 1 (trained, then every dev part), M's dev
#      evaluation (variants M and MS) with E084's M seed 0 at those steps;
#   4. phase 2: heldout100e drawn (heldout100b, c, d written first if they are not: their rules) and fetched; the
#      decode check at full size (S seed 0, dev's first scene with more than one part, parts 0 and 1; 8 GB); S seeds
#      0 and 1 and M seed 0 on heldout100e with the coder;
#   5. M seed 1 (E084's, when its run is done): dev and heldout100e; the note's block.
# One job at a time beside the other queues (gsclab.gpuroom, 4 GB; the full decode check 8 GB; checked twice 30 s
# apart; reserved in logs/gpu_reservations/e085.json; capped with GSCLAB_GPU_FRACTION). A job that stops without
# results is tried once more. Resumable (a job whose results.json exists is skipped; a training whose checkpoint.pt
# exists only evaluates).
#   scripts/train/tmux_run.sh e085 scripts/train/queue_E085.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e085.json
CONFIG=${ROOT}/configs/fcgs/e085.yaml
NEED=4
NEED_CHECK=8
E084=${ROOT}/outputs/E084/phase1/lmb0.0004
OUT=outputs/E085
STAGING=/datasets/_dl3dv_gs_staging_heldout100e
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
trap 'rm -f "${RESERVATION}"' EXIT
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
reserve() {
    until room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
stop() { echo "[$(date -u +%FT%T)] E085 $1: stopping"; release; exit 1; }
direct() {  # out, overrides...: the module itself (unlogged, the trial), capped, with its peak
    local out=$1; shift
    mkdir -p "${out}"
    GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_MODE=disabled \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.capped \
        --gpu-fraction "$(fraction "${NEED}")" --threads 4 --report-peak gsclab.fcgs_scene_memory "${CONFIG}" \
        "data.model_path=${out}" "$@" < /dev/null
}
job() {  # need, name, overrides...: one logged job (gsclab.launch), tried twice; 0 when its results exist
    local need=$1 name=$2; shift 2
    local out="${OUT}/${name}"
    for attempt in 1 2; do
        [[ -f "${out}/results.json" ]] && break
        reserve "${need}"
        echo "[$(date -u +%FT%T)] E085 ${name} starts (reserved ${need} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${need}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.launch --exp E085 \
            --name "${name}" --module gsclab.fcgs_scene_memory --config "${CONFIG}" --output "${out}" --no-ledger \
            --tags "fcgs,memory,scene" -- "$@" < /dev/null
        release
    done
    [[ -f "${out}/results.json" ]] && echo "[$(date -u +%FT%T)] E085 ${name} done"
}
wait_for() {  # file: until it exists (another queue's run)
    until [[ -f "$1" ]]; do sleep 600; done
}

# ---------------------------------------------------------------- 1. the trial (not used for anything)
TRIAL=${ROOT}/${OUT}/_trial
if [[ ! -f "${TRIAL}/checked" ]]; then
    reserve "${NEED}"
    echo "[$(date -u +%FT%T)] E085 trial starts"
    [[ -f "${TRIAL}/S/results.json" ]] || direct "${TRIAL}/S" arm=S seed=0 steps=300 dev_every=300 dev_scenes=1 \
        log_every=50 final_eval=false
    [[ -f "${TRIAL}/S/results.json" ]] || stop "trial: S failed"
    [[ -f "${TRIAL}/eval_M/results.json" ]] || direct "${TRIAL}/eval_M" arm=M seed=0 mode=eval scenes=dev \
        multi_part_only=true max_scenes=1 "checkpoint=${E084}/M_seed0/checkpoint.pt"
    [[ -f "${TRIAL}/eval_M/results.json" ]] || stop "trial: M's evaluation failed"
    [[ -f "${TRIAL}/eval_S/results.json" ]] || direct "${TRIAL}/eval_S" arm=S seed=0 mode=eval scenes=dev \
        multi_part_only=true max_scenes=1 coded=true "checkpoint=${TRIAL}/S/checkpoint.pt"
    [[ -f "${TRIAL}/eval_S/results.json" ]] || stop "trial: S's coded evaluation failed"
    [[ -f "${TRIAL}/decode_S/results.json" ]] || direct "${TRIAL}/decode_S" arm=S seed=0 mode=decode_check \
        decode_scenes=1 decode_rows=200000 "checkpoint=${TRIAL}/S/checkpoint.pt"
    release
    .venv/bin/python scripts/train/e085_trial_check.py "${TRIAL}" "${E084}" || stop "trial: a check failed"
    date -u +%FT%T > "${TRIAL}/checked"
    echo "[$(date -u +%FT%T)] E085 trial passed (S: 300 steps at full size; M and MS equal E084's and the probe's bits; S coded; the decode check of two parts)"
fi

# ---------------------------------------------------------------- 2. E084's budget check
wait_for "${E084}/M_seed0/results.json"
wait_for "${E084}/M_seed0_40k/results.json"
STEPS=$(CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_memory_form --budget) \
    || stop "E084's budget check could not be read"
SUFFIX=$([[ ${STEPS} -eq 40000 ]] && echo _40k)
echo "[$(date -u +%FT%T)] E085 steps: ${STEPS} (E084's budget check)"

# ---------------------------------------------------------------- 3. phase 1 (dev)
for seed in 0 1; do
    job "${NEED}" "phase1/lmb0.0004/S_seed${seed}${SUFFIX}" arm=S seed=${seed} steps=${STEPS} \
        || stop "S seed ${seed} failed twice"
done
job "${NEED}" "phase1/lmb0.0004/M_seed0${SUFFIX}_dev" arm=M seed=0 mode=eval scenes=dev \
    "checkpoint=${E084}/M_seed0${SUFFIX}/checkpoint.pt" || stop "M seed 0's dev evaluation failed twice"
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_scene_memory

# ---------------------------------------------------------------- 4. phase 2 (heldout100e)
for name in heldout100b heldout100c heldout100d heldout100e; do
    [[ -f "configs/fcgs/${name}.json" ]] || .venv/bin/python -m gsclab.dl3dv_gs_heldout_more draw "${name}" \
        || stop "the draw of ${name} failed"
done
.venv/bin/python -m gsclab.dl3dv_gs_heldout_more fetch heldout100e --staging "${STAGING}" \
    || .venv/bin/python -m gsclab.dl3dv_gs_heldout_more fetch heldout100e --staging "${STAGING}" \
    || stop "heldout100e could not be fetched"
.venv/bin/python -m gsclab.dl3dv_gs_heldout_more verify heldout100e || stop "heldout100e's files do not verify"
S0=${ROOT}/${OUT}/phase1/lmb0.0004/S_seed0${SUFFIX}/checkpoint.pt
job "${NEED_CHECK}" "phase2/lmb0.0004/decode_S_seed0" arm=S seed=0 mode=decode_check decode_scenes=1 \
    "checkpoint=${S0}" || stop "the decode check failed twice"
.venv/bin/python - "${OUT}/phase2/lmb0.0004/decode_S_seed0/results.json" <<'PY' || stop "the decode check does not match"
import json
import sys
check = json.loads(open(sys.argv[1]).read())["fcgs"]
print("decode check:", check["all_equal"])
assert check["all_equal"]
PY
for seed in 0 1; do
    job "${NEED}" "phase2/lmb0.0004/S_seed${seed}" arm=S seed=${seed} mode=eval scenes=heldout100e coded=true \
        "checkpoint=${ROOT}/${OUT}/phase1/lmb0.0004/S_seed${seed}${SUFFIX}/checkpoint.pt" \
        || stop "S seed ${seed} on heldout100e failed twice"
done
job "${NEED}" "phase2/lmb0.0004/M_seed0" arm=M seed=0 mode=eval scenes=heldout100e coded=true \
    "checkpoint=${E084}/M_seed0${SUFFIX}/checkpoint.pt" || stop "M seed 0 on heldout100e failed twice"

# ---------------------------------------------------------------- 5. M seed 1 (E084's run), then the block
wait_for "${E084}/M_seed1${SUFFIX}/results.json"
job "${NEED}" "phase1/lmb0.0004/M_seed1${SUFFIX}_dev" arm=M seed=1 mode=eval scenes=dev \
    "checkpoint=${E084}/M_seed1${SUFFIX}/checkpoint.pt" || stop "M seed 1's dev evaluation failed twice"
job "${NEED}" "phase2/lmb0.0004/M_seed1" arm=M seed=1 mode=eval scenes=heldout100e coded=true \
    "checkpoint=${E084}/M_seed1${SUFFIX}/checkpoint.pt" || stop "M seed 1 on heldout100e failed twice"
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_scene_memory
echo "[$(date -u +%FT%T)] E085 done"
