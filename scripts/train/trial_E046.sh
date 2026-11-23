#!/usr/bin/env bash
# E046's trial (E041's shared prior learnt on more DL3DV scenes), not used for any verdict: at 1/4 resolution and 600
# iterations,
#   the first new scene of the drawn order (gsclab.dl3dv) through the official Scaffold-GS stage;
#   PD's pretraining (gsclab.models.cosa_prior_pretrain, the views kept as uint8) on it and on E041's first scene
#   (E041's trial Scaffold-GS stage), then counter with the prior frozen and unsent;
# then the ledger and decode checks of every coded scene. Writes outputs/E046/_trial/checked when it passes.
# Run by the queue, or by hand as a short probe (gsclab.gpuroom then checks only the budget):
#   TRIAL_GB=4 scripts/train/trial_E046.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e046_trial.json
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
E041_SCENE=074b65972001df859504b51561de914b800856c49debd41ded904ed1b2e196bd
NEW_SCENE=$(CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.dl3dv | head -1)
PD=(model.orbit_linear=true model.dict_entries=128 model.dict_dim=32 model.dict_hidden=64)
SHORT=(data.resolution=4 train.iterations=600 "train.offset_mask_prune_iterations=[400]")
list() { local IFS=,; echo "[$*]"; }
ledger_check() {  # run dir
    .venv/bin/python - "$1" <<'PY'
import sys
from pathlib import Path
from gsclab.bitstream import components, ledger_for_run
run = Path(sys.argv[1])
parts = ledger_for_run(run, int_codec=False)
assert sum(components(parts).values()) == len((run / "scene.bin").read_bytes())
print(f"ledger OK: {run.name} {parts['total']} B (entropy model {parts['entropy_model']} B)")
PY
}
cosa() {  # gb module [args...]: a direct (unlogged) trial job in COSA's folder
    local gb=$1 module=$2
    shift 2
    (cd third_party/COSA-GS && PYTHONPATH="${ROOT}/src:$(pwd)" WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        ../../.venv/bin/python -m gsclab.capped --gpu-fraction "$(fraction "${gb}")" --threads 4 --report-peak "${module}" "$@")
}
TRIAL=outputs/E046/_trial
[[ -f "${TRIAL}/checked" ]] && exit 0
[[ -n ${NEW_SCENE} ]] || { echo "[$(date -u +%FT%T)] E046 trial: no DL3DV candidate: stopping"; exit 1; }
reserve "${TRIAL_GB}"
echo "[$(date -u +%FT%T)] E046 trial starts (new scene ${NEW_SCENE:0:16})"
old="${ROOT}/outputs/E041/_trial/scaffold/${E041_SCENE:0:16}/point_cloud/iteration_600"
[[ -f "${old}/extra_params.pt" ]] || { echo "[$(date -u +%FT%T)] E046 trial: no ${old}: stopping"; release; exit 1; }
new="${ROOT}/${TRIAL}/scaffold/${NEW_SCENE:0:16}"
[[ -f "${new}/point_cloud/iteration_600/extra_params.pt" ]] || { rm -rf "${new}"; cosa "${TRIAL_GB}" gsclab.models.scaffold_shared \
    config/scaffold15k_mipnerf360.yaml "data.root=${DL3DV}" "data.scene=${NEW_SCENE}" "data.model_path=${new}" \
    data.resolution=4 data.data_device=cpu model.physical_voxel_size=0.0 train.iterations=600; }
[[ -f "${new}/point_cloud/iteration_600/extra_params.pt" ]] || { echo "[$(date -u +%FT%T)] E046 trial: no Scaffold-GS stage for ${NEW_SCENE:0:16}: stopping"; release; exit 1; }
echo "[$(date -u +%FT%T)] E046 trial: ${NEW_SCENE:0:16} has $(CUDA_VISIBLE_DEVICES= .venv/bin/python -c "from gsclab import dl3dv; print(dl3dv.anchors('${new}/point_cloud/iteration_600/point_cloud.ply'))") anchors after 600 iterations"
[[ -f "${TRIAL}/pretrain/results.json" ]] || { rm -rf "${TRIAL}/pretrain"; cosa "${TRIAL_GB}" gsclab.models.cosa_prior_pretrain \
    config/codec30k_mipnerf360.yaml "${PD[@]}" model.physical_voxel_size=0.0 "${SHORT[@]}" train.log_interval=100 \
    "pretrain.sources=$(list "${DL3DV}/${E041_SCENE}" "${DL3DV}/${NEW_SCENE}")" \
    "pretrain.scaffolds=$(list "${old}" "${new}/point_cloud/iteration_600")" "pretrain.lambdas=[0.0006,0.0006]" \
    "data.model_path=${ROOT}/${TRIAL}/pretrain"; }
[[ -f "${TRIAL}/pretrain/shared_prior.pt" ]] || { echo "[$(date -u +%FT%T)] E046 trial: no shared prior: stopping"; release; exit 1; }
dev="${ROOT}/${TRIAL}/counter_quarter"
[[ -f "${dev}/results.json" ]] || { rm -rf "${dev}"; cosa "${TRIAL_GB}" gsclab.models.cosa_shared_prior config/codec30k_mipnerf360.yaml \
    "${PD[@]}" "model.shared_prior=${ROOT}/${TRIAL}/pretrain/shared_prior.pt" "data.source_path=${ROOT}/data/mipnerf360/counter" \
    "data.scaffold_model=${ROOT}/outputs/scaffold15k/mipnerf360/counter/point_cloud/iteration_15000" \
    "data.model_path=${dev}" "${SHORT[@]}" train.lambda_rate=0.002 train.eval_interval=0; }
release
[[ -f "${dev}/results.json" ]] || { echo "[$(date -u +%FT%T)] E046 trial: the development run failed: stopping"; exit 1; }
echo '{"module": "gsclab.models.cosa_shared_prior"}' > "${dev}/launch.json"
for run in "${TRIAL}/pretrain/scenes/${E041_SCENE:0:16}" "${TRIAL}/pretrain/scenes/${NEW_SCENE:0:16}" "${dev}"; do
    ledger_check "${run}" || { echo "[$(date -u +%FT%T)] E046 trial: ledger check failed (${run})"; exit 1; }
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${run}" \
        || { echo "[$(date -u +%FT%T)] E046 trial: decode_check failed (${run})"; exit 1; }
done
peak=$(tail -1 "${TRIAL}/pretrain/metrics.jsonl" | .venv/bin/python -c "import json, sys; print(f\"{json.load(sys.stdin)['peak_rss_gib']:.2f}\")")
date -u +%FT%T > "${TRIAL}/checked"
echo "[$(date -u +%FT%T)] E046 trial passed (a new DL3DV scene's Scaffold-GS stage, the prior learnt on it and E041's first scene with peak RAM ${peak} GiB, counter with it unsent, ledger and decode checks)"
exit 0
