#!/usr/bin/env bash
# E045's trial (docs/experiments/E045_shared_prior_no_dict.md), not used for the verdict: E041's trial without the
# dictionary (two DL3DV scenes at 1/4 resolution: E041's trial Scaffold-GS stages, the shared prior learnt 600
# iterations; counter's P at 1/4 resolution), ledger and decode checks. Writes outputs/E045/_trial/checked when it
# passes. Run by queue_E045.sh, or by hand before it (a short probe to gsclab.gpuroom, which then checks only the
# budget): TRIAL_GB=3.5 scripts/train/trial_E045.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e045_trial.json
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
trap 'rm -f "${RESERVATION}"' EXIT
TRIAL_GB=${TRIAL_GB:-4}
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
reserve() {
    until room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
ROOT=$(pwd)
DL3DV=/datasets/DL3DV
SCENES=(074b65972001df859504b51561de914b800856c49debd41ded904ed1b2e196bd
        43975facb299a5806ef8dff56bef08a7992c23fc6246aff203e1894b8c56a334)
P=(model.orbit_linear=true model.dict_entries=0)
list() { local IFS=,; echo "[$*]"; }
ledger_check() {  # run dir
    .venv/bin/python - "$1" <<'PY2'
import sys
from pathlib import Path
from gsclab.bitstream import components, ledger_for_run
run = Path(sys.argv[1])
parts = ledger_for_run(run, int_codec=False)
assert sum(components(parts).values()) == len((run / "scene.bin").read_bytes())
print(f"ledger OK: {run.name} {parts['total']} B (entropy model {parts['entropy_model']} B)")
PY2
}
cosa() {  # gb module [args...]: a direct (unlogged) trial job in COSA's folder
    local gb=$1 module=$2
    shift 2
    (cd third_party/COSA-GS && PYTHONPATH="${ROOT}/src:$(pwd)" WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        ../../.venv/bin/python -m gsclab.capped --gpu-fraction "$(fraction "${gb}")" --threads 4 --report-peak "${module}" "$@")
}
TRIAL=outputs/E045/_trial
[[ -f "${TRIAL}/checked" ]] && exit 0
reserve "${TRIAL_GB}"
echo "[$(date -u +%FT%T)] E045 trial starts"
scaffolds=()
for scene in "${SCENES[@]}"; do
    scaffold="${ROOT}/outputs/E041/_trial/scaffold/${scene:0:16}/point_cloud/iteration_600"
    [[ -f "${scaffold}/extra_params.pt" ]] || { echo "[$(date -u +%FT%T)] E045 trial: no ${scaffold}: stopping"; release; exit 1; }
    scaffolds+=("${scaffold}")
done
[[ -f "${TRIAL}/pretrain/results.json" ]] || { rm -rf "${TRIAL}/pretrain"; cosa "${TRIAL_GB}" gsclab.models.cosa_prior_pretrain \
    config/codec30k_mipnerf360.yaml "${P[@]}" model.physical_voxel_size=0.0 data.resolution=4 train.iterations=600 \
    "train.offset_mask_prune_iterations=[400]" train.log_interval=100 \
    "pretrain.sources=$(list "${DL3DV}/${SCENES[0]}" "${DL3DV}/${SCENES[1]}")" \
    "pretrain.scaffolds=$(list "${scaffolds[@]}")" "pretrain.lambdas=[0.002,0.008]" "data.model_path=${ROOT}/${TRIAL}/pretrain"; }
[[ -f "${TRIAL}/pretrain/shared_prior.pt" ]] || { echo "[$(date -u +%FT%T)] E045 trial: no shared prior: stopping"; release; exit 1; }
dev="${ROOT}/${TRIAL}/counter_quarter"
[[ -f "${dev}/results.json" ]] || { rm -rf "${dev}"; cosa "${TRIAL_GB}" gsclab.models.cosa_shared_prior config/codec30k_mipnerf360.yaml "${P[@]}" \
    "model.shared_prior=${ROOT}/${TRIAL}/pretrain/shared_prior.pt" "data.source_path=${ROOT}/data/mipnerf360/counter" \
    "data.scaffold_model=${ROOT}/outputs/scaffold15k/mipnerf360/counter/point_cloud/iteration_15000" \
    "data.model_path=${dev}" data.resolution=4 train.iterations=600 "train.offset_mask_prune_iterations=[400]" \
    train.lambda_rate=0.002 train.eval_interval=0; }
release
[[ -f "${dev}/results.json" ]] || { echo "[$(date -u +%FT%T)] E045 trial: the development run failed: stopping"; exit 1; }
echo '{"module": "gsclab.models.cosa_shared_prior"}' > "${dev}/launch.json"
for run in "${TRIAL}/pretrain/scenes/${SCENES[0]:0:16}" "${TRIAL}/pretrain/scenes/${SCENES[1]:0:16}" "${dev}"; do
    ledger_check "${run}" || { echo "[$(date -u +%FT%T)] E045 trial: ledger check failed (${run})"; exit 1; }
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${run}" \
        || { echo "[$(date -u +%FT%T)] E045 trial: decode_check failed (${run})"; exit 1; }
done
date -u +%FT%T > "${TRIAL}/checked"
echo "[$(date -u +%FT%T)] E045 trial passed (the shared prior without the dictionary, scenes coded without it, ledger and decode checks)"
exit 0
