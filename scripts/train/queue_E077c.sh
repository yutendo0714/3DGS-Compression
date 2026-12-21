#!/usr/bin/env bash
# E077's phase 2 (docs/experiments/E077_fcgs_part_token.md, the entry of 2026-12-21 10:13): FM, lambda 1e-4, seed 0,
# the one evaluation queue_E077b.sh skipped. Its two attempts there ran out of their 3.5 GB in FCGS's coder (the CDF
# tables of a 100,000-symbol file spanning 954 levels, 364 MiB each, up to four at once; W&B wi5d5fsb, and ke3co0l0,
# stopped by hand since it ran the old coder). gsclab.fcgs_dict.coded_rows now codes with encode_mixed (the same
# bytes, a table of at most 64 MiB at a time), and queue_E077b.sh's later evaluations use it. This queue
#   1. runs that evaluation with queue_E077b.sh's command and settings (gsclab.launch, 3.5 GB, tried twice), as soon as
#      there is room (configs/gpu_order.txt ranks e077c right after e077b);
#   2. writes the note's block (gsclab.analysis.fcgs_token) if queue_E077b.sh has ended by then (otherwise
#      queue_E077b.sh writes it at its end, with this run's results).
# The decision registered on 12-17 06:11 was "an evaluation that runs out is tried once more, then skipped (and rerun
# later at 4 GB)"; it runs at 3.5 GB since the coder's peak no longer grows with the symbols' range (same values).
#   scripts/train/tmux_run.sh e077c scripts/train/queue_E077c.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e077c.json
E069_CONFIG=${ROOT}/configs/fcgs/e069.yaml
E069=${ROOT}/outputs/E069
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
        echo "[$(date -u +%FT%T)] E077 phase2/${name} starts (reserved ${need} GB, attempt ${attempt}; queue_E077c.sh)"
        GSCLAB_GPU_FRACTION=$(fraction "${need}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.launch --exp E077 \
            --name "phase2/${name}" --module "${module}" --config "${config}" --output "${out}" --no-ledger \
            --tags "fcgs,part-token,phase2" -- "$@" < /dev/null
        release
    done
    [[ -f "${out}/results.json" ]]
}

lam=0.0001
seed=0
job "${NEED}" "lmb${lam}/FM_seed${seed}" gsclab.fcgs_train_heldout "${E069_CONFIG}" arm=FM lam=${lam} seed=${seed} \
    "scene_set=${DRAW}" "checkpoint=${E069}/lmb${lam}/FM_seed${seed}_80k/checkpoint.pt" \
    || { echo "[$(date -u +%FT%T)] E077 phase2/lmb${lam}/FM_seed${seed} failed twice: stopping"; exit 1; }
if pgrep -f "[q]ueue_E077b[.]sh" > /dev/null; then
    echo "[$(date -u +%FT%T)] E077 phase2/lmb${lam}/FM_seed${seed} done; queue_E077b.sh still runs and writes the block"
else
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_token
    echo "[$(date -u +%FT%T)] E077 phase2/lmb${lam}/FM_seed${seed} done; the block written"
fi
echo "[$(date -u +%FT%T)] E077 phase 2 (queue_E077c.sh) done"
