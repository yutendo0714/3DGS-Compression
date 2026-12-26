#!/usr/bin/env bash
# E091 (docs/experiments/E091_fcgs_error_memory.md): readers of E084's memory that also use what the frozen FM predicted at
# every remembered row (E), against M as it is and against the same readers with a memory of the symbols only (V).
# gsclab.fcgs_error_train, configs/fcgs/e091.yaml:
#   0. the row files of seeds 0 and 1 (FM and M are frozen: what they give for a drawn row is computed once);
#   1. the six arms trained side by side (seeds 0 and 1), dev's drawn rows measured at the end; the note's rule chooses the
#      form (gsclab.analysis.fcgs_error_readers --form);
#   2. the chosen form coded and decoded by the whole-file codec (gsclab.fcgs_codec, two processes) on the first 200,000
#      Gaussians of dev's first scene; then heldout100f (E086's set, once its fetch is complete and verified): FM, M, E and V
#      of the form on every row with the coder, seeds 0 and 1; the note's block.
# Stages 0 and 1 are small guests beside the queues (scripts/analysis/hand_probes/ops/patient_run.sh: they start only if the
# card itself has room, and give way to a queue whose job ended: the rows between two scenes, the training between two steps,
# to go on later with the same bits, gsclab.exact_resume); stage 2 reserves its room as every queue (gsclab.gpuroom).
# Resumable: finished files, trainings and scenes are kept.
#   scripts/train/tmux_run.sh e091 scripts/train/queue_E091.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e091.json
CONFIG=${ROOT}/configs/fcgs/e091.yaml
MODULE=gsclab.fcgs_error_train
GUEST=scripts/analysis/hand_probes/ops/patient_run.sh
OUT=outputs/E091
NEED_ROWS=3.0
NEED_TRAIN=3.0
NEED=4
CARD_GB=24
trap 'rm -f "${RESERVATION}"' EXIT
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
stop() { echo "[$(date -u +%FT%T)] E091 $1: stopping"; rm -f "${RESERVATION}"; exit 1; }
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
reserve() {
    until room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }

# ---------------------------------------------------------------- 0. the row files
rows() {  # seed, split
    local mark=${ROOT}/${OUT}/rows/seed$1/$2.complete
    [[ -f "${mark}" ]] && return 0
    echo "[$(date -u +%FT%T)] E091 rows of seed $1, $2"
    GSCLAB_GPU_FRACTION=$(fraction "${NEED_ROWS}") "${GUEST}" e091_guest "${NEED_ROWS}" 96 .venv/bin/python -W ignore -m "${MODULE}" \
        "${CONFIG}" "data.model_path=${ROOT}/${OUT}/rows/seed$1/_$2" mode=rows "split=$2" "seed=$1" give_way=e091_guest \
        || return 1
    date -u +%FT%T > "${mark}"
    echo "[$(date -u +%FT%T)] E091 rows of seed $1, $2: complete"
}

# ---------------------------------------------------------------- 1. the six arms (after the seed's row files)
for seed in 0 1; do
    for split in dev train; do
        rows "${seed}" "${split}" || rows "${seed}" "${split}" || stop "the rows of seed ${seed} (${split}) failed twice"
    done
    out="${OUT}/stage1/seed${seed}"
    for attempt in 1 2; do
        [[ -f "${out}/results.json" ]] && break
        echo "[$(date -u +%FT%T)] E091 stage 1 seed ${seed} (attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${NEED_TRAIN}") "${GUEST}" e091_guest "${NEED_TRAIN}" 96 .venv/bin/python -m gsclab.launch \
            --exp E091 --name "stage1/seed${seed}" --module "${MODULE}" --config "${CONFIG}" --output "${out}" --no-ledger \
            --tags "fcgs,memory,error-memory,stage1" -- mode=train "seed=${seed}" give_way=e091_guest
    done
    [[ -f "${out}/results.json" ]] || stop "stage 1: seed ${seed} failed twice"
    echo "[$(date -u +%FT%T)] E091 stage 1 seed ${seed} done"
done
FORM=$(.venv/bin/python -m gsclab.analysis.fcgs_error_readers --form) || stop "the form could not be chosen"
.venv/bin/python -m gsclab.analysis.fcgs_error_readers
echo "[$(date -u +%FT%T)] E091 form: ${FORM}"

# ---------------------------------------------------------------- 2. the held-out scenes
export GSCLAB_GPU_FRACTION=$(fraction "${NEED}")
CODEC=${OUT}/stage2/codec
if [[ ! -f "${CODEC}/checked" ]]; then
    mkdir -p "${CODEC}"
    PLY=$(CUDA_VISIBLE_DEVICES= .venv/bin/python -c "from gsclab.fcgs_train import splits; print(splits()['dev'][0])")
    CKPT=${OUT}/stage1/seed0/checkpoint.pt
    reserve "${NEED}"
    .venv/bin/python -W ignore -m gsclab.fcgs_codec encode "${PLY}" "${CODEC}/scene.bin" --arm "E091:E.${FORM}" --checkpoint "${CKPT}" \
        --rows 200000 --parts 1 \
        && .venv/bin/python -W ignore -m gsclab.fcgs_codec decode "${CODEC}/scene.bin" "${CODEC}/decoded.pt" --checkpoint "${CKPT}"
    release
    .venv/bin/python -m gsclab.fcgs_codec check "${CODEC}/scene.bin" "${CODEC}/decoded.pt" || stop "the file does not decode exactly"
    date -u +%FT%T > "${CODEC}/checked"
    echo "[$(date -u +%FT%T)] E091 the file of E.${FORM} decodes exactly in another process"
fi
fetched() {  # 0 when the fetch of heldout100f is complete (every scene of the draw hashed in its manifest)
    CUDA_VISIBLE_DEVICES= .venv/bin/python - <<'PY'
import json
import sys

from gsclab.dl3dv_gs_heldout_late import more

draw, manifest = more.path_of("heldout100f"), more.manifest_of("heldout100f")
if not draw.exists() or not manifest.exists():
    sys.exit(1)
rows = json.loads(draw.read_text())["scenes"]
record = json.loads(manifest.read_text())["scenes"]
sys.exit(0 if all(record.get(r["scene_id"], {}).get("ply_sha256") for r in rows) else 1)
PY
}
told=""
until fetched; do
    [[ -z ${told} ]] && echo "[$(date -u +%FT%T)] E091 waits for the fetch of heldout100f" && told=1 \
        && .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --idle > /dev/null 2>&1
    sleep 1800
done
.venv/bin/python -m gsclab.dl3dv_gs_heldout_late verify heldout100f || stop "heldout100f's files do not verify"
for seed in 0 1; do
    out="${OUT}/stage2/seed${seed}"
    for attempt in 1 2; do
        [[ -f "${out}/results.json" ]] && break
        reserve "${NEED}"
        echo "[$(date -u +%FT%T)] E091 stage 2 seed ${seed} starts (reserved ${NEED} GB, attempt ${attempt})"
        .venv/bin/python -m gsclab.launch --exp E091 --name "stage2/seed${seed}" --module "${MODULE}" --config "${CONFIG}" \
            --output "${out}" --no-ledger --tags "fcgs,memory,error-memory,stage2" -- mode=scenes "seed=${seed}" \
            scene_set=heldout100f "arms=E.${FORM},V.${FORM}" "coded=M,E.${FORM},V.${FORM}" \
            "checkpoint=${ROOT}/${OUT}/stage1/seed${seed}/checkpoint.pt" < /dev/null
        release
    done
    [[ -f "${out}/results.json" ]] || stop "stage 2: seed ${seed} failed twice"
    echo "[$(date -u +%FT%T)] E091 stage 2 seed ${seed} done"
done
.venv/bin/python -m gsclab.analysis.fcgs_error_readers
echo "[$(date -u +%FT%T)] E091 done"
