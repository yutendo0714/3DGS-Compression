#!/usr/bin/env bash
# E051's trial (E047's shared geometric block learnt with pretraining seed 1), not used for any verdict: at 1/4
# resolution and 600 iterations,
#   GD's form of the shared block learnt with train.seed=1 on two DL3DV scenes (E041's trial Scaffold-GS stages,
#   gsclab.models.cosa_geo_pretrain); its config must say seed 1 and its block must differ from E047's trial block
#   (seed 0, the same two scenes): the relative L2 distance is printed and must be at least 0.01;
#   counter with that block frozen and unsent (gsclab.models.cosa_orbit_geo on Orbit-T);
# then the ledger and decode checks of every coded scene. Writes outputs/E051/_trial/checked when it passes.
# Run by the queue, or by hand as a short probe (gsclab.gpuroom then checks only the budget):
#   TRIAL_GB=6 scripts/train/trial_E051.sh
# 6 GB as E047's trial (G and GD on counter ran out of memory at 4 GB).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e051_trial.json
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
DICT=(model.geo_dict_entries=128 model.geo_dict_dim=32 model.geo_dict_hidden=64)
SHORT=(data.resolution=4 train.iterations=600 "train.offset_mask_prune_iterations=[400]")
COUNTER=("data.source_path=${ROOT}/data/mipnerf360/counter"
         "data.scaffold_model=${ROOT}/outputs/scaffold15k/mipnerf360/counter/point_cloud/iteration_15000"
         train.lambda_rate=0.002 train.eval_interval=0)
SEED0_BLOCK=${ROOT}/outputs/E047/_trial/pretrain/shared_prior.pt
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
seed_check() {  # pretraining dir: its config says seed 1 and its block differs from E047's trial block (seed 0)
    CUDA_VISIBLE_DEVICES= .venv/bin/python - "$1" "${SEED0_BLOCK}" <<'PY'
import math
import sys
from pathlib import Path
import torch
import yaml
run, seed0 = Path(sys.argv[1]), Path(sys.argv[2])
seed = yaml.safe_load((run / "config.yaml").read_text())["train"]["seed"]
assert seed == 1, f"the trial's pretraining ran with seed {seed}"
new, old = (torch.load(p, map_location="cpu", weights_only=False)["state"] for p in (run / "shared_prior.pt", seed0))
assert set(new) == set(old), "the two blocks have different parameters"
diff = math.sqrt(sum(float((new[k].double() - old[k].double()).pow(2).sum()) for k in new))
norm = math.sqrt(sum(float(old[k].double().pow(2).sum()) for k in old))
print(f"seed check: config seed {seed}; block distance to E047's trial block (seed 0) {diff / norm:.4f} (relative L2)")
assert diff / norm >= 0.01, "the block is (nearly) the seed-0 block: the seed did not take effect"
PY
}
cosa() {  # gb module [args...]: a direct (unlogged) trial job in COSA's folder
    local gb=$1 module=$2
    shift 2
    (cd third_party/COSA-GS && PYTHONPATH="${ROOT}/src:$(pwd)" WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        ../../.venv/bin/python -m gsclab.capped --gpu-fraction "$(fraction "${gb}")" --threads 4 --report-peak "${module}" "$@")
}
TRIAL=outputs/E051/_trial
[[ -f "${TRIAL}/checked" ]] && exit 0
[[ -f "${SEED0_BLOCK}" ]] || { echo "[$(date -u +%FT%T)] E051 trial: no ${SEED0_BLOCK}: stopping"; exit 1; }
scaffolds=()
for scene in "${SCENES[@]}"; do
    scaffold="${ROOT}/outputs/E041/_trial/scaffold/${scene:0:16}/point_cloud/iteration_600"
    [[ -f "${scaffold}/extra_params.pt" ]] || { echo "[$(date -u +%FT%T)] E051 trial: no ${scaffold}: stopping"; exit 1; }
    scaffolds+=("${scaffold}")
done
reserve "${TRIAL_GB}"
echo "[$(date -u +%FT%T)] E051 trial starts"
[[ -f "${TRIAL}/pretrain/results.json" ]] || { rm -rf "${TRIAL}/pretrain"; cosa "${TRIAL_GB}" gsclab.models.cosa_geo_pretrain \
    config/codec30k_mipnerf360.yaml "${O3[@]}" "${GEO[@]}" "${DICT[@]}" model.physical_voxel_size=0.0 "${SHORT[@]}" \
    train.log_interval=100 train.seed=1 "pretrain.sources=$(list "${DL3DV}/${SCENES[0]}" "${DL3DV}/${SCENES[1]}")" \
    "pretrain.scaffolds=$(list "${scaffolds[@]}")" "pretrain.lambdas=[0.002,0.008]" "data.model_path=${ROOT}/${TRIAL}/pretrain"; }
[[ -f "${TRIAL}/pretrain/shared_prior.pt" ]] || { echo "[$(date -u +%FT%T)] E051 trial: no shared block: stopping"; release; exit 1; }
gd="${ROOT}/${TRIAL}/counter_quarter_gdb"
[[ -f "${gd}/results.json" ]] || { rm -rf "${gd}"; cosa "${TRIAL_GB}" gsclab.models.cosa_orbit_geo config/codec30k_mipnerf360.yaml \
    "${O3[@]}" "${GEO[@]}" "${DICT[@]}" "model.shared_prior=${ROOT}/${TRIAL}/pretrain/shared_prior.pt" "${COUNTER[@]}" \
    "${SHORT[@]}" "data.model_path=${gd}"; }
release
[[ -f "${gd}/results.json" ]] || { echo "[$(date -u +%FT%T)] E051 trial: ${gd} failed: stopping"; exit 1; }
echo '{"module": "gsclab.models.cosa_orbit_geo"}' > "${gd}/launch.json"
seed_check "${ROOT}/${TRIAL}/pretrain" || { echo "[$(date -u +%FT%T)] E051 trial: seed check failed: stopping"; exit 1; }
for run in "${TRIAL}/pretrain/scenes/${SCENES[0]:0:16}" "${TRIAL}/pretrain/scenes/${SCENES[1]:0:16}" "${gd}"; do
    ledger_check "${run}" || { echo "[$(date -u +%FT%T)] E051 trial: ledger check failed (${run})"; exit 1; }
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${run}" \
        || { echo "[$(date -u +%FT%T)] E051 trial: decode_check failed (${run})"; exit 1; }
done
date -u +%FT%T > "${TRIAL}/checked"
echo "[$(date -u +%FT%T)] E051 trial passed (GD's block learnt with seed 1 on two scenes, apart from the seed-0 block; GDb at 1/4 resolution; ledger and decode checks)"
exit 0
