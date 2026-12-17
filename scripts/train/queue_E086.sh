#!/usr/bin/env bash
# E086 (docs/experiments/E086_fcgs_posterior_source.md): the posterior over the copy source on E084's M (no training:
# gsclab.fcgs_posterior, configs/fcgs/e086.yaml; the posterior of each stream as the note fixed it):
#   1. the trial (outputs/E086/_trial, unlogged, used for nothing else), with E084's M seed 0 (20,000 steps): the
#      decode check of feq and geo on the first 200,000 rows of dev's first scene; dev's first scene evaluated with
#      the coder (its "m" and "fm" bits must equal E084's final evaluation of that scene); stops unless both hold;
#   2. waits for E084's budget check (its steps; no GPU claimed while waiting);
#   3. phase 1 (dev; descriptive): P_seed0 with M seed 0 at those steps, every dev part, with the coder;
#   4. phase 2: heldout100f drawn by its rule (heldout100b .. e first if absent: their rules) and fetched; the decode
#      check at full size (dev's first scene, part 0, 7.5 GB); P_seed0 on heldout100f; P_seed1 once E084's M seed 1 at
#      those steps is done; the note's block.
# One job at a time beside the other queues (gsclab.gpuroom, 3.5 GB; the full decode check 7.5 GB; checked twice 30 s
# apart; reserved in logs/gpu_reservations/e086.json; capped with GSCLAB_GPU_FRACTION). A job that stops without
# results is tried once more. Resumable (a job whose results.json exists is skipped).
#   scripts/train/tmux_run.sh e086 scripts/train/queue_E086.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e086.json
CONFIG=${ROOT}/configs/fcgs/e086.yaml
NEED=3.5
NEED_CHECK=7.5
E084=${ROOT}/outputs/E084/phase1/lmb0.0004
OUT=outputs/E086
DRAW=configs/fcgs/heldout100f.json
STAGING=/datasets/_dl3dv_gs_staging_heldout100f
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
stop() { echo "[$(date -u +%FT%T)] E086 $1: stopping"; release; exit 1; }
direct() {  # out, overrides...: the module itself (unlogged, the trial), capped, with its peak
    local out=$1; shift
    mkdir -p "${out}"
    GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_MODE=disabled \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.capped \
        --gpu-fraction "$(fraction "${NEED}")" --threads 4 --report-peak gsclab.fcgs_posterior "${CONFIG}" \
        "data.model_path=${out}" "$@" < /dev/null
}
job() {  # need, name, overrides...: one logged job (gsclab.launch), tried twice; 0 when its results exist
    local need=$1 name=$2; shift 2
    local out="${OUT}/${name}"
    for attempt in 1 2; do
        [[ -f "${out}/results.json" ]] && break
        reserve "${need}"
        echo "[$(date -u +%FT%T)] E086 ${name} starts (reserved ${need} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${need}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.launch --exp E086 \
            --name "${name}" --module gsclab.fcgs_posterior --config "${CONFIG}" --output "${out}" --no-ledger \
            --tags "fcgs,memory,posterior" -- "$@" < /dev/null
        release
    done
    [[ -f "${out}/results.json" ]] && echo "[$(date -u +%FT%T)] E086 ${name} done"
}
wait_for() {  # file: until it exists (another queue's run)
    until [[ -f "$1" ]]; do sleep 600; done
}
exact() {  # results.json of a decode check: 0 when every check holds
    .venv/bin/python -c "import json, sys; sys.exit(0 if json.load(open('$1'))['fcgs']['all_equal'] else 1)"
}

# ---------------------------------------------------------------- 1. the trial (not used for anything)
TRIAL=${ROOT}/${OUT}/_trial
if [[ ! -f "${TRIAL}/checked" ]]; then
    reserve "${NEED}"
    echo "[$(date -u +%FT%T)] E086 trial starts"
    [[ -f "${TRIAL}/decode/results.json" ]] || direct "${TRIAL}/decode" mode=decode_check seed=0 dev_scenes=1 \
        decode_rows=200000 "checkpoint=${E084}/M_seed0/checkpoint.pt"
    [[ -f "${TRIAL}/eval/results.json" ]] || direct "${TRIAL}/eval" mode=evaluate seed=0 scene_set=dev limit=1 \
        coded=true "checkpoint=${E084}/M_seed0/checkpoint.pt"
    release
    exact "${TRIAL}/decode/results.json" || stop "trial: the small decode check is not exact"
    .venv/bin/python - "${TRIAL}/eval/results.json" "${E084}/M_seed0/results.json" <<'PY' || stop "trial: a check failed"
import json
import sys
mine = json.load(open(sys.argv[1]))["fcgs"]["scenes"]
ref = json.load(open(sys.argv[2]))["fcgs"]["dev"]
(sid, v), = mine.items()
worst = 0.0
for s in ("fea", "feq", "geo"):
    for k, rk in (("m", "ideal"), ("fm", "fm")):
        worst = max(worst, abs(v[s][k] - ref[sid][s][rk]) / ref[sid][s][rk])
    print(f"trial {sid[:12]} {s}: P {v[s]['ideal']:.0f} M {v[s]['m']:.0f} FM {v[s]['fm']:.0f} "
          f"coded P {v[s]['coded']:.0f} M {v[s]['coded_m']:.0f}")
print("trial: largest relative difference of M and FM from E084's evaluation", worst)
assert worst < 1e-6
PY
    date -u +%FT%T > "${TRIAL}/checked"
    echo "[$(date -u +%FT%T)] E086 trial passed (the small decode check exact; M and FM equal E084's evaluation)"
fi

# ---------------------------------------------------------------- 2. E084's budget check
wait_for "${E084}/M_seed0/results.json"
wait_for "${E084}/M_seed0_40k/results.json"
STEPS=$(CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_memory_form --budget) \
    || stop "E084's budget check could not be read"
SUFFIX=$([[ ${STEPS} -eq 40000 ]] && echo _40k)
echo "[$(date -u +%FT%T)] E086 steps: ${STEPS} (E084's budget check)"

# ---------------------------------------------------------------- 3. phase 1 (dev; descriptive)
job "${NEED}" "phase1/lmb0.0004/P_seed0${SUFFIX}" mode=evaluate seed=0 scene_set=dev coded=true \
    "checkpoint=${E084}/M_seed0${SUFFIX}/checkpoint.pt" || stop "phase 1 failed twice"
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_posterior_source

# ---------------------------------------------------------------- 4. phase 2 (heldout100f)
[[ -f "${DRAW}" ]] || .venv/bin/python -m gsclab.dl3dv_gs_heldout_late draw heldout100f || stop "the draw failed"
.venv/bin/python -m gsclab.dl3dv_gs_heldout_late fetch heldout100f --staging "${STAGING}" \
    || .venv/bin/python -m gsclab.dl3dv_gs_heldout_late fetch heldout100f --staging "${STAGING}" \
    || stop "heldout100f could not be fetched"
.venv/bin/python -m gsclab.dl3dv_gs_heldout_late verify heldout100f || stop "heldout100f's files do not verify"
echo "[$(date -u +%FT%T)] E086 heldout100f fetched and verified"
job "${NEED_CHECK}" "phase2/lmb0.0004/decode_seed0${SUFFIX}" mode=decode_check seed=0 dev_scenes=1 \
    "checkpoint=${E084}/M_seed0${SUFFIX}/checkpoint.pt" || stop "the decode check failed twice"
exact "${OUT}/phase2/lmb0.0004/decode_seed0${SUFFIX}/results.json" || stop "the decode check is not exact"
echo "[$(date -u +%FT%T)] E086 decode check exact"
job "${NEED}" "phase2/lmb0.0004/P_seed0${SUFFIX}" mode=evaluate seed=0 "scene_set=${DRAW}" coded=true \
    "checkpoint=${E084}/M_seed0${SUFFIX}/checkpoint.pt" || stop "P seed 0 failed twice"
wait_for "${E084}/M_seed1${SUFFIX}/results.json"
job "${NEED}" "phase2/lmb0.0004/P_seed1${SUFFIX}" mode=evaluate seed=1 "scene_set=${DRAW}" coded=true \
    "checkpoint=${E084}/M_seed1${SUFFIX}/checkpoint.pt" || stop "P seed 1 failed twice"
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_posterior_source
echo "[$(date -u +%FT%T)] E086 done"
