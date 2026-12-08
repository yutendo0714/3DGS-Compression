#!/usr/bin/env bash
# E069's test phase (docs/experiments/E069_fcgs_dictionary.md). Start it only after every training run is done and
# the note's budget check is written; the argument names the trained runs the check chose: "40k" (the runs
# outputs/E069/lmb<l>/<arm>_seed<s>) or "80k" (lmb<l>/<arm>_seed<s>_80k, if every run was redone at 80,000 steps).
#   1. decode checks (mode=decode_check): FR, FM, FD, FDr at every lambda, seed 0, on the first part of 3 dev
#      scenes; the queue stops if any is not exact;
#   2. the test runs (mode=test) on the 100 test scenes: F0 at every lambda (with the shared streams), then the 24
#      trained runs.
# One job at a time beside the other queues (gsclab.gpuroom, reserved in logs/gpu_reservations/e069t.json;
# configs/gpu_order.txt ranks e069t right after e069): 8 GB for a decode check, 4 GB for a test run. A decode check
# holds the encoder's and the decoder's arrays and grids of a 1M-Gaussian part at once: 5.26 GiB at the peak on dev
# scene 1's first part (901,351 Gaussians; FD_seed0_80k, 12-08), more than 5.5 GiB on scene 0's (1M); a test run's
# peak was 2.96 GiB on the largest dev part seen (858,533 fea rows).
#   scripts/train/tmux_run.sh e069t scripts/train/queue_E069t.sh 40k
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
BUDGET=${1:?"40k or 80k (the note's budget check)"}
[[ ${BUDGET} == 40k || ${BUDGET} == 80k ]] || { echo "budget: 40k or 80k" >&2; exit 2; }
TAG=$([[ ${BUDGET} == 80k ]] && echo "_80k" || echo "")
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e069t.json
CONFIG=${ROOT}/configs/fcgs/e069.yaml
NEED_CHECK=8
NEED_TEST=4
NEED=${NEED_CHECK}                      # job() reserves NEED: the decode checks first, then the test runs (below)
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

job() {  # name, overrides...
    local name=$1; shift
    local out="outputs/E069/${name}"
    for attempt in 1 2; do
        [[ -f "${out}/results.json" ]] && break
        reserve "${NEED}"
        echo "[$(date -u +%FT%T)] E069 ${name} starts (reserved ${NEED} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.launch --exp E069 \
            --name "${name}" --module gsclab.fcgs_train --config "${CONFIG}" --output "${out}" --no-ledger \
            --tags fcgs,dictionary,test-phase -- "$@" < /dev/null
        release
    done
    [[ -f "${out}/results.json" ]]
}

for lam in 0.0004 0.0001 0.0016; do
    for arm in FD FM FDr FR; do
        name="check/lmb${lam}/${arm}_seed0${TAG}"
        job "${name}" mode=decode_check arm=${arm} lam=${lam} seed=0 dev_scenes=3 \
            checkpoint=${ROOT}/outputs/E069/lmb${lam}/${arm}_seed0${TAG}/checkpoint.pt \
            || { echo "[$(date -u +%FT%T)] E069 ${name} failed twice: stopping"; exit 1; }
        .venv/bin/python -c "import json, sys; sys.exit(0 if json.load(open('outputs/E069/${name}/results.json'))['fcgs']['all_equal'] else 1)" \
            || { echo "[$(date -u +%FT%T)] E069 ${name}: decode check FAILED: stopping"; exit 1; }
        echo "[$(date -u +%FT%T)] E069 ${name} exact"
    done
done
NEED=${NEED_TEST}
for lam in 0.0004 0.0001 0.0016; do
    job "test/lmb${lam}/F0" mode=test arm=F0 lam=${lam} seed=0 \
        || echo "[$(date -u +%FT%T)] E069 test/lmb${lam}/F0 failed twice: skipped"
    for seed in 0 1; do
        for arm in FD FM FDr FR; do
            job "test/lmb${lam}/${arm}_seed${seed}${TAG}" mode=test arm=${arm} lam=${lam} seed=${seed} \
                checkpoint=${ROOT}/outputs/E069/lmb${lam}/${arm}_seed${seed}${TAG}/checkpoint.pt \
                || echo "[$(date -u +%FT%T)] E069 test/lmb${lam}/${arm}_seed${seed}${TAG} failed twice: skipped"
        done
    done
done
echo "[$(date -u +%FT%T)] E069 test done"
