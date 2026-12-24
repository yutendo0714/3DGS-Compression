#!/usr/bin/env bash
# E077's phase 2 (docs/experiments/E077_fcgs_part_token.md, the entry of 2026-12-24 12:05): FDpT, lambda 16e-4, seed 0,
# the evaluation queue_E077b.sh skipped on 12-24. Its first attempt (W&B 7apijj2w, 06:06:48-11:32) ran out of its
# 3.5 GB in gsclab.fcgs_entropy.prepare's one-pass quantize of a part with about 983,040 fea rows (FCGS's quantize held
# three N x 256 float tensors at once, 2.8 GiB); the second (0npcqr2t, from 11:38:49) ran the same code and was stopped
# by hand at 11:57:42, before that part. prepare now quantizes piece by piece (3223451: the same values, bit for bit;
# about 1.8 GiB less at that point), and queue_E077b.sh's later evaluations use it. This queue
#   1. runs that evaluation with queue_E077b.sh's command and settings (gsclab.launch, 3.5 GB, tried twice), as soon as
#      there is room (configs/gpu_order.txt ranks e077d right after e077c);
#   2. writes the note's block (gsclab.analysis.fcgs_token) if neither queue_E077b.sh nor queue_E077c.sh runs by then
#      (otherwise the one of them that ends last writes it, with this run's results).
# The decision registered on 12-17 06:11 was "an evaluation that runs out is tried once more, then skipped (and rerun
# later at 4 GB)"; it runs at 3.5 GB since prepare no longer holds those three tensors (same values), as
# queue_E077c.sh does after the coder's fix.
#   scripts/train/tmux_run.sh e077d scripts/train/queue_E077d.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e077d.json
TOKEN_CONFIG=${ROOT}/configs/fcgs/e077.yaml
OUT=outputs/E077/phase2
DRAW=configs/fcgs/heldout100b.json
NEED=3.5
CARD_GB=""
until [[ "${CARD_GB}" =~ ^[0-9.]+$ ]]; do      # nvidia-smi can fail under load (exit 255): ask again
    CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 2>/dev/null | awk '{print $1 / 1024}')
    [[ "${CARD_GB}" =~ ^[0-9.]+$ ]] || sleep 60
done
trap 'rm -f "${RESERVATION}"' EXIT
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
reserve() {
    until room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
job() {  # need, name, module, config, overrides...: one logged job (gsclab.launch), tried twice; 0 when its results exist
    local need=$1 name=$2 module=$3 config=$4; shift 4
    local out="${OUT}/${name}"
    for attempt in 1 2; do
        [[ -f "${out}/results.json" ]] && break
        reserve "${need}"
        echo "[$(date -u +%FT%T)] E077 phase2/${name} starts (reserved ${need} GB, attempt ${attempt}; queue_E077d.sh)"
        GSCLAB_GPU_FRACTION=$(fraction "${need}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.launch --exp E077 \
            --name "phase2/${name}" --module "${module}" --config "${config}" --output "${out}" --no-ledger \
            --tags "fcgs,part-token,phase2" -- "$@" < /dev/null
        release
    done
    [[ -f "${out}/results.json" ]]
}

lam=0.0016
seed=0
arm=FDpT
job "${NEED}" "lmb${lam}/${arm}_seed${seed}" gsclab.fcgs_token_train "${TOKEN_CONFIG}" mode=evaluate arm=${arm} \
    lam=${lam} seed=${seed} "scene_set=${DRAW}" coded=true \
    || { echo "[$(date -u +%FT%T)] E077 phase2/lmb${lam}/${arm}_seed${seed} failed twice: stopping"; exit 1; }
if pgrep -f "[q]ueue_E077[bc][.]sh" > /dev/null; then
    echo "[$(date -u +%FT%T)] E077 phase2/lmb${lam}/${arm}_seed${seed} done; queue_E077b.sh or queue_E077c.sh still runs and writes the block"
else
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_token
    echo "[$(date -u +%FT%T)] E077 phase2/lmb${lam}/${arm}_seed${seed} done; the block written"
fi
echo "[$(date -u +%FT%T)] E077 phase 2 (queue_E077d.sh) done"
