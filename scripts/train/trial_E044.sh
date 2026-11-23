#!/usr/bin/env bash
# E044's trial (docs/experiments/E044_shared_render_film_pretrain.md), not used for the verdict: two DL3DV scenes at
# 1/4 resolution, 300 iterations each, learning the shared set with each scene's FiLM -> counter's stage A at 1/4
# resolution (600 iterations) -> stage B (600 iterations, lambda 0.002); ledger and decode checks. Writes
# outputs/E044/_trial/checked when it passes. Run by queue_E044.sh, or by hand before it (then it is a short probe
# to gsclab.gpuroom, which checks only the budget): TRIAL_GB=2.8 scripts/train/trial_E044.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e044_trial.json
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
ROOT=$(pwd)
DL3DV=/datasets/DL3DV
SCENES=(074b65972001df859504b51561de914b800856c49debd41ded904ed1b2e196bd
        43975facb299a5806ef8dff56bef08a7992c23fc6246aff203e1894b8c56a334
        6fbb0354e2b939279dfe3e25a1d94217e9daa94da7377efeb0a39ded1dfe27ad
        9689fea83d4cb285a0c58c9fa4fab8d6bc7c24ccd304b40a1f6dd894856ea1fe
        a9b62a7796b03c591b1cf55f4dcd7b26e39853eb4ab9c1ea7143785a269feeee
        bc292846ddda1896ed49dca9adb6d12b997a84846b53e4b4d13d150dbd4ae123
        bd0f9df661fc4a9fb14fa4283c929030ecf92bda6e774ea679f7c3298158970e
        c54e29f37afa1e39674e91579ec6738eb24ca300acc7c50b5ab02b0f626d8569)     # E035's eight scenes, same order
list() { local IFS=,; echo "[$*]"; }
SOURCES=()
for scene in "${SCENES[@]}"; do SOURCES+=("${DL3DV}/${scene}"); done
SET=${ROOT}/outputs/E044/shared/p128f
TRIAL_GB=${TRIAL_GB:-4}
ledger_check() {  # run dir
    .venv/bin/python - "$1" <<'PY'
import sys
from pathlib import Path
from gsclab.bitstream import components, ledger_for_run
run = Path(sys.argv[1])
parts = ledger_for_run(run, int_codec=False)
assert sum(components(parts).values()) == len((run / "scene.bin").read_bytes())
print(f"ledger OK: {run.name} {parts['total']} B (render MLP {parts['render_mlp']} B)")
PY
}
cosa() {  # gb module [args...]: a direct (unlogged) trial job in COSA's folder
    local gb=$1 module=$2
    shift 2
    (cd third_party/COSA-GS && PYTHONPATH="${ROOT}/src:$(pwd)" WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        ../../.venv/bin/python -m gsclab.capped --gpu-fraction "$(fraction "${gb}")" --threads 4 --report-peak "${module}" "$@")
}
launch() {  # gb name module output [launch options and -- overrides...]
    local gb=$1 name=$2 module=$3 output=$4
    shift 4
    reserve "${gb}"
    echo "[$(date -u +%FT%T)] E044 ${name} starts (reserved ${gb} GB)"
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.launch \
        --exp E044 --name "${name}" --module "${module}" --output "${output}" "$@" \
        || echo "[$(date -u +%FT%T)] E044 ${name} failed"
    release
}

# ---------------------------------------------------------------- trial (not used for the verdict)
TRIAL=outputs/E044/_trial
if [[ ! -f "${TRIAL}/checked" ]]; then
    reserve "${TRIAL_GB}"
    echo "[$(date -u +%FT%T)] E044 trial starts"
    [[ -f "${TRIAL}/shared/shared_mlp.pt" ]] || { rm -rf "${TRIAL}/shared"; cosa "${TRIAL_GB}" gsclab.models.scaffold_shared_pretrain \
        config/scaffold15k_mipnerf360.yaml model.physical_voxel_size=0.0 data.resolution=4 train.iterations=300 \
        "pretrain.scenes=$(list "${SOURCES[@]:0:2}")" pretrain.hidden=128 pretrain.film=true \
        "data.model_path=${ROOT}/${TRIAL}/shared"; }
    [[ -f "${TRIAL}/shared/shared_mlp.pt" ]] || { echo "[$(date -u +%FT%T)] E044 trial: pretraining failed: stopping"; release; exit 1; }
    scaffold="${ROOT}/${TRIAL}/scaffold"
    [[ -f "${scaffold}/point_cloud/iteration_600/shared_mlp.json" ]] || { rm -rf "${scaffold}"; cosa "${TRIAL_GB}" gsclab.models.scaffold_film \
        config/scaffold15k_mipnerf360.yaml "data.root=${ROOT}/data/mipnerf360" data.scene=counter "data.model_path=${scaffold}" \
        data.resolution=4 data.data_device=cpu train.iterations=600 "shared.mlp=${ROOT}/${TRIAL}/shared/shared_mlp.pt" \
        shared.film=true; }
    [[ -f "${scaffold}/point_cloud/iteration_600/shared_mlp.json" ]] || { echo "[$(date -u +%FT%T)] E044 trial: stage A failed: stopping"; release; exit 1; }
    dev="${ROOT}/${TRIAL}/codec"
    [[ -f "${dev}/results.json" ]] || { rm -rf "${dev}"; cosa "${TRIAL_GB}" gsclab.models.cosa_shared_film config/codec30k_mipnerf360.yaml \
        "model.shared_mlp=${ROOT}/${TRIAL}/shared/shared_mlp.pt" model.shared_film=true \
        "data.source_path=${ROOT}/data/mipnerf360/counter" "data.scaffold_model=${scaffold}/point_cloud/iteration_600" \
        "data.model_path=${dev}" data.resolution=4 train.iterations=600 "train.offset_mask_prune_iterations=[400]" \
        train.lambda_rate=0.002 train.eval_interval=0; }
    release
    [[ -f "${dev}/results.json" ]] || { echo "[$(date -u +%FT%T)] E044 trial: stage B failed: stopping"; exit 1; }
    echo '{"module": "gsclab.models.cosa_shared_film"}' > "${dev}/launch.json"
    ledger_check "${dev}" || { echo "[$(date -u +%FT%T)] E044 trial: ledger check failed"; exit 1; }
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${dev}" \
        || { echo "[$(date -u +%FT%T)] E044 trial: decode_check failed"; exit 1; }
    date -u +%FT%T > "${TRIAL}/checked"
    echo "[$(date -u +%FT%T)] E044 trial passed (pretraining with FiLM, stage A, stage B, ledger and decode checks)"
fi

exit 0
