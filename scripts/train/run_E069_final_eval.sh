#!/usr/bin/env bash
# E069 (docs/experiments/E069_fcgs_dictionary.md): the final dev evaluation of a training run whose training finished
# and whose final evaluation did not (gsclab.fcgs_train mode=final_eval, from the run's checkpoint.pt, written into
# the run's own directory). One-off of 12-08: FD_seed0_80k ran out of its 4 GB in the final evaluation (19:29) and
# the queue began the run again; that second attempt was stopped (19:35) and its 4 GB held for this evaluation
# (logs/gpu_reservations/fd069eval.json, the E069 queue's own slot): this script takes no room of its own.
#   scripts/train/tmux_run.sh fd069e scripts/train/run_E069_final_eval.sh lmb0.0004/FD_seed0_80k 9uaxxn0i \
#       arm=FD lam=0.0004 seed=0 steps=80000
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
name=$1; train_run=$2; shift 2
out="outputs/E069/${name}"
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
FRACTION=$(awk -v c="${CARD_GB}" 'BEGIN { printf "%.3f", 4 / c }')        # the queue's cap (4 GB)
[[ -f "${out}/checkpoint.pt" ]] || { echo "no checkpoint in ${out}"; exit 1; }
[[ -f "${out}/results.json" ]] && { echo "${out}/results.json exists"; exit 1; }
echo "[$(date -u +%FT%T)] E069 ${name} final evaluation starts (training run ${train_run})"
GSCLAB_GPU_FRACTION=${FRACTION} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    .venv/bin/python -m gsclab.launch --exp E069 --name "${name}" --module gsclab.fcgs_train \
    --config "${ROOT}/configs/fcgs/e069.yaml" --output "${out}" --no-ledger --tags fcgs,dictionary,final_eval \
    --notes "final dev evaluation from checkpoint.pt; the training run is W&B ${train_run} (its curves are copied here from metrics.jsonl)" \
    -- "$@" mode=final_eval checkpoint="${ROOT}/${out}/checkpoint.pt" < /dev/null
rc=$?
echo "[$(date -u +%FT%T)] E069 ${name} final evaluation exit ${rc}"
exit ${rc}
