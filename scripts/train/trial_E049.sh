#!/usr/bin/env bash
# E049's trial (E047's geometric dictionary with the query centred and scaled over the scene's anchors and matched by
# cosine), not used for any verdict: at 1/4 resolution and 600 iterations, the shared geometric block with the
# dictionary learnt on two DL3DV scenes (E041's trial Scaffold-GS stages, gsclab.models.cosa_geo_pretrain with
# model.geo_dict_norm=true), then counter with it frozen and unsent (GDN); then the ledger and decode checks of every
# coded scene. 600 iterations say nothing about a collapse (E047's GD had not collapsed at 600), so the dictionary's
# use is not checked here. Writes outputs/E049/_trial/checked when it passes.
# Run by the queue, or by hand as a short probe (gsclab.gpuroom then checks only the budget):
#   TRIAL_GB=6 scripts/train/trial_E049.sh
# 6 GB as E047's trial (4 GB ran out of memory on counter's 302,688 anchors, 2026-11-23).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e049_trial.json
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
trap 'rm -f "${RESERVATION}"' EXIT
TRIAL_GB=${TRIAL_GB:-6}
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
O3=(model.orbit_rotation=true model.orbit_channel_steps=true)
GEO=(model.geo_width=32 model.geo_scales=5)
DICT=(model.geo_dict_entries=128 model.geo_dict_dim=32 model.geo_dict_hidden=64 model.geo_dict_norm=true)
SHORT=(data.resolution=4 train.iterations=600 "train.offset_mask_prune_iterations=[400]")
COUNTER=("data.source_path=${ROOT}/data/mipnerf360/counter"
         "data.scaffold_model=${ROOT}/outputs/scaffold15k/mipnerf360/counter/point_cloud/iteration_15000"
         train.lambda_rate=0.002 train.eval_interval=0)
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
TRIAL=outputs/E049/_trial
[[ -f "${TRIAL}/checked" ]] && exit 0
reserve "${TRIAL_GB}"
echo "[$(date -u +%FT%T)] E049 trial starts"
scaffolds=()
for scene in "${SCENES[@]}"; do
    scaffold="${ROOT}/outputs/E041/_trial/scaffold/${scene:0:16}/point_cloud/iteration_600"
    [[ -f "${scaffold}/extra_params.pt" ]] || { echo "[$(date -u +%FT%T)] E049 trial: no ${scaffold}: stopping"; release; exit 1; }
    scaffolds+=("${scaffold}")
done
[[ -f "${TRIAL}/pretrain/results.json" ]] || { rm -rf "${TRIAL}/pretrain"; cosa "${TRIAL_GB}" gsclab.models.cosa_geo_pretrain \
    config/codec30k_mipnerf360.yaml "${O3[@]}" "${GEO[@]}" "${DICT[@]}" model.physical_voxel_size=0.0 "${SHORT[@]}" \
    train.log_interval=100 "pretrain.sources=$(list "${DL3DV}/${SCENES[0]}" "${DL3DV}/${SCENES[1]}")" \
    "pretrain.scaffolds=$(list "${scaffolds[@]}")" "pretrain.lambdas=[0.002,0.008]" "data.model_path=${ROOT}/${TRIAL}/pretrain"; }
[[ -f "${TRIAL}/pretrain/shared_prior.pt" ]] || { echo "[$(date -u +%FT%T)] E049 trial: no shared block: stopping"; release; exit 1; }
gd="${ROOT}/${TRIAL}/counter_quarter_gdn"
[[ -f "${gd}/results.json" ]] || { rm -rf "${gd}"; cosa "${TRIAL_GB}" gsclab.models.cosa_orbit_geo config/codec30k_mipnerf360.yaml \
    "${O3[@]}" "${GEO[@]}" "${DICT[@]}" "model.shared_prior=${ROOT}/${TRIAL}/pretrain/shared_prior.pt" "${COUNTER[@]}" \
    "${SHORT[@]}" "data.model_path=${gd}"; }
release
for run in "${gd}"; do
    [[ -f "${run}/results.json" ]] || { echo "[$(date -u +%FT%T)] E049 trial: ${run} failed: stopping"; exit 1; }
    echo '{"module": "gsclab.models.cosa_orbit_geo"}' > "${run}/launch.json"
done
for run in "${TRIAL}/pretrain/scenes/${SCENES[0]:0:16}" "${TRIAL}/pretrain/scenes/${SCENES[1]:0:16}" "${gd}"; do
    ledger_check "${run}" || { echo "[$(date -u +%FT%T)] E049 trial: ledger check failed (${run})"; exit 1; }
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${run}" \
        || { echo "[$(date -u +%FT%T)] E049 trial: decode_check failed (${run})"; exit 1; }
done
date -u +%FT%T > "${TRIAL}/checked"
echo "[$(date -u +%FT%T)] E049 trial passed (GDN at 1/4 resolution, the shared block with the normalised query learnt on two scenes, ledger and decode checks)"
exit 0
