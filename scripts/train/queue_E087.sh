#!/usr/bin/env bash
# E087 (docs/experiments/E087_fcgs_window_memory.md): the learnt memory whose candidates are the decoder's whole window
# (the part's rows before the row's sub-stage, and the scene's earlier parts; gsclab.fcgs_window_memory,
# configs/fcgs/e087.yaml), on E069's FM (frozen), lambda 4e-4, seeds 0 and 1:
#   1. the trial (outputs/E087/_trial, run by hand before the note was fixed; unlogged, used for nothing else) must
#      pass scripts/train/e087_trial_check.py;
#   2. E084's budget check (its M seed 0 at 20,000 and 40,000 steps) gives the steps;
#   3. phase 1 (dev; descriptive, it does not decide phase 2): W seeds 0 and 1 (trained, then every dev part), and
#      each checkpoint's dev evaluation under E086's plan (W and WP, the ideal bits);
#   4. phase 2: waits until E085's fetch of heldout100e is complete (every scene of the draw hashed in its manifest),
#      verifies the files; the decode check at full size (W seed 0 with the plan, dev's first scene with more than one
#      part, parts 0 and 1; 8 GB); W seeds 0 and 1 on heldout100e with the coder (W and WP); once E085's S and M
#      seeds 0 and 1 on heldout100e exist, the note's block.
# One job at a time beside the other queues (gsclab.gpuroom, 4 GB; the full decode check 8 GB; checked twice 30 s
# apart; reserved in logs/gpu_reservations/e087.json; capped with GSCLAB_GPU_FRACTION). A job that stops without
# results is tried once more. Resumable (a job whose results.json exists is skipped; a training whose checkpoint.pt
# exists only evaluates).
#   scripts/train/tmux_run.sh e087 scripts/train/queue_E087.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e087.json
CONFIG=${ROOT}/configs/fcgs/e087.yaml
NEED=4
NEED_CHECK=8
E084=${ROOT}/outputs/E084/phase1/lmb0.0004
E085=${ROOT}/outputs/E085/phase2/lmb0.0004
OUT=outputs/E087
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
stop() { echo "[$(date -u +%FT%T)] E087 $1: stopping"; release; exit 1; }
job() {  # need, name, overrides...: one logged job (gsclab.launch), tried twice; 0 when its results exist
    local need=$1 name=$2; shift 2
    local out="${OUT}/${name}"
    for attempt in 1 2; do
        [[ -f "${out}/results.json" ]] && break
        reserve "${need}"
        echo "[$(date -u +%FT%T)] E087 ${name} starts (reserved ${need} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${need}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.launch --exp E087 \
            --name "${name}" --module gsclab.fcgs_window_memory --config "${CONFIG}" --output "${out}" --no-ledger \
            --tags "fcgs,memory,window" -- "$@" < /dev/null
        release
    done
    [[ -f "${out}/results.json" ]] && echo "[$(date -u +%FT%T)] E087 ${name} done"
}
wait_for() {  # file: until it exists (another queue's run)
    until [[ -f "$1" ]]; do sleep 600; done
}
exact() {  # results.json of a decode check: 0 when every check holds
    .venv/bin/python -c "import json, sys; sys.exit(0 if json.load(open('$1'))['fcgs']['all_equal'] else 1)"
}
fetched() {  # 0 when E085's fetch of heldout100e is complete (every scene of the draw hashed in its manifest)
    CUDA_VISIBLE_DEVICES= .venv/bin/python - <<'PY'
import json
import sys

from gsclab.dl3dv_gs_heldout_more import manifest_of, path_of

draw, manifest = path_of("heldout100e"), manifest_of("heldout100e")
if not draw.exists() or not manifest.exists():
    sys.exit(1)
rows = json.loads(draw.read_text())["scenes"]
record = json.loads(manifest.read_text())["scenes"]
sys.exit(0 if all(record.get(r["scene_id"], {}).get("ply_sha256") for r in rows) else 1)
PY
}

# ---------------------------------------------------------------- 1. the trial (run by hand; not used for anything)
TRIAL=${ROOT}/${OUT}/_trial
if [[ ! -f "${TRIAL}/checked" ]]; then
    .venv/bin/python scripts/train/e087_trial_check.py "${TRIAL}" || stop "trial: a check failed"
    date -u +%FT%T > "${TRIAL}/checked"
    echo "[$(date -u +%FT%T)] E087 trial passed (W: 300 steps at full size; M, MW, S, MP equal E084's, probe 5's, E085's and E086's bits; W coded; the decode check of two parts)"
fi

# ---------------------------------------------------------------- 2. E084's budget check
wait_for "${E084}/M_seed0/results.json"
wait_for "${E084}/M_seed0_40k/results.json"
STEPS=$(CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_memory_form --budget) \
    || stop "E084's budget check could not be read"
SUFFIX=$([[ ${STEPS} -eq 40000 ]] && echo _40k)
echo "[$(date -u +%FT%T)] E087 steps: ${STEPS} (E084's budget check)"

# ---------------------------------------------------------------- 3. phase 1 (dev; descriptive)
for seed in 0 1; do
    job "${NEED}" "phase1/lmb0.0004/W_seed${seed}${SUFFIX}" arm=W seed=${seed} steps=${STEPS} \
        || stop "W seed ${seed} failed twice"
    job "${NEED}" "phase1/lmb0.0004/W_seed${seed}${SUFFIX}_dev" arm=W seed=${seed} mode=eval scenes=dev \
        "checkpoint=${ROOT}/${OUT}/phase1/lmb0.0004/W_seed${seed}${SUFFIX}/checkpoint.pt" \
        || stop "W seed ${seed}'s dev evaluation failed twice"
done
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_window_memory

# ---------------------------------------------------------------- 4. phase 2 (heldout100e)
told=""
until fetched; do
    [[ -z ${told} ]] && echo "[$(date -u +%FT%T)] E087 waits for E085's fetch of heldout100e" && told=1
    sleep 1800
done
.venv/bin/python -m gsclab.dl3dv_gs_heldout_more verify heldout100e || stop "heldout100e's files do not verify"
echo "[$(date -u +%FT%T)] E087 heldout100e verified"
W0=${ROOT}/${OUT}/phase1/lmb0.0004/W_seed0${SUFFIX}/checkpoint.pt
job "${NEED_CHECK}" "phase2/lmb0.0004/decode_W_seed0" arm=W seed=0 mode=decode_check decode_scenes=1 \
    "checkpoint=${W0}" || stop "the decode check failed twice"
exact "${OUT}/phase2/lmb0.0004/decode_W_seed0/results.json" || stop "the decode check is not exact"
echo "[$(date -u +%FT%T)] E087 decode check exact"
for seed in 0 1; do
    job "${NEED}" "phase2/lmb0.0004/W_seed${seed}" arm=W seed=${seed} mode=eval scenes=heldout100e coded=true \
        "checkpoint=${ROOT}/${OUT}/phase1/lmb0.0004/W_seed${seed}${SUFFIX}/checkpoint.pt" \
        || stop "W seed ${seed} on heldout100e failed twice"
done
for arm in S M; do                  # E085's references (S for H87-W; M for the description)
    wait_for "${E085}/${arm}_seed0/results.json"
    wait_for "${E085}/${arm}_seed1/results.json"
done
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_window_memory
echo "[$(date -u +%FT%T)] E087 done"
