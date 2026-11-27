#!/usr/bin/env bash
# E048's trial (the dictionary shared and unsent beside COSA's entropy model trained and sent per scene from a
# pretraining), not used for any verdict: counter at 1/4 resolution and 600 iterations,
#   AD  from E041's PD6 (the dictionary block frozen, unsent; the prior trained and sent);
#   A   from E045's P6 (no dictionary; the prior trained and sent);
# then the ledger and decode checks, and that each sends COSA's whole entropy model (19,504 parameters, 39,008 B).
# Writes outputs/E048/_trial/checked when it passes.
# Run by the queue, or by hand as a short probe (gsclab.gpuroom then checks only the budget):
#   TRIAL_GB=4.5 scripts/train/trial_E048.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e048_trial.json
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
trap 'rm -f "${RESERVATION}"' EXIT
TRIAL_GB=${TRIAL_GB:-4.5}       # E041's trial (PD, the same counter at 1/4 resolution) passed at 4 GB
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
reserve() {
    until room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
ROOT=$(pwd)
PD6=${ROOT}/outputs/E041/pretrain/pd6/shared_prior.pt
P6=${ROOT}/outputs/E045/pretrain/p6/shared_prior.pt
AD=(model.orbit_linear=true model.dict_entries=128 model.dict_dim=32 model.dict_hidden=64 "model.shared_prior=${PD6}")
A=(model.orbit_linear=true model.dict_entries=0 "model.shared_prior=${P6}")
SHORT=(data.resolution=4 train.iterations=600 "train.offset_mask_prune_iterations=[400]")
COUNTER=("data.source_path=${ROOT}/data/mipnerf360/counter"
         "data.scaffold_model=${ROOT}/outputs/scaffold15k/mipnerf360/counter/point_cloud/iteration_15000"
         train.lambda_rate=0.002 train.eval_interval=0)
ledger_check() {  # run dir: the parts sum to scene.bin, and the whole entropy model is sent
    .venv/bin/python - "$1" <<'PY'
import sys
from pathlib import Path
from gsclab.bitstream import components, ledger_for_run
run = Path(sys.argv[1])
parts = ledger_for_run(run, int_codec=False)
assert sum(components(parts).values()) == len((run / "scene.bin").read_bytes())
assert parts["entropy_model"] == 39008, f"entropy model {parts['entropy_model']} B, expected COSA's whole model (39,008 B)"
print(f"ledger OK: {run.name} {parts['total']} B (entropy model {parts['entropy_model']} B)")
PY
}
cosa() {  # gb module [args...]: a direct (unlogged) trial job in COSA's folder
    local gb=$1 module=$2
    shift 2
    (cd third_party/COSA-GS && PYTHONPATH="${ROOT}/src:$(pwd)" WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        ../../.venv/bin/python -m gsclab.capped --gpu-fraction "$(fraction "${gb}")" --threads 4 --report-peak "${module}" "$@")
}
TRIAL=outputs/E048/_trial
[[ -f "${TRIAL}/checked" ]] && exit 0
for file in "${PD6}" "${P6}"; do
    [[ -f "${file}" ]] || { echo "[$(date -u +%FT%T)] E048 trial: no ${file}: stopping"; exit 1; }
done
reserve "${TRIAL_GB}"
echo "[$(date -u +%FT%T)] E048 trial starts"
ad="${ROOT}/${TRIAL}/counter_quarter_ad"
[[ -f "${ad}/results.json" ]] || { rm -rf "${ad}"; cosa "${TRIAL_GB}" gsclab.models.cosa_dict_prior config/codec30k_mipnerf360.yaml \
    "${AD[@]}" "${COUNTER[@]}" "${SHORT[@]}" "data.model_path=${ad}"; }
a="${ROOT}/${TRIAL}/counter_quarter_a"
[[ -f "${a}/results.json" ]] || { rm -rf "${a}"; cosa "${TRIAL_GB}" gsclab.models.cosa_dict_prior config/codec30k_mipnerf360.yaml \
    "${A[@]}" "${COUNTER[@]}" "${SHORT[@]}" "data.model_path=${a}"; }
release
for run in "${ad}" "${a}"; do
    [[ -f "${run}/results.json" ]] || { echo "[$(date -u +%FT%T)] E048 trial: ${run} failed: stopping"; exit 1; }
    echo '{"module": "gsclab.models.cosa_dict_prior"}' > "${run}/launch.json"
    ledger_check "${run}" || { echo "[$(date -u +%FT%T)] E048 trial: ledger check failed (${run})"; exit 1; }
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${run}" \
        || { echo "[$(date -u +%FT%T)] E048 trial: decode_check failed (${run})"; exit 1; }
done
date -u +%FT%T > "${TRIAL}/checked"
echo "[$(date -u +%FT%T)] E048 trial passed (AD and A at 1/4 resolution, ledger and decode checks, COSA's whole entropy model sent)"
exit 0
