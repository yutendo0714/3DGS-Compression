#!/usr/bin/env bash
# E041 (docs/experiments/E041_shared_prior.md): the entropy model after the coordinate encoder, with a 128-entry
# dictionary, learnt on six DL3DV scenes at once (gsclab.models.cosa_prior_pretrain) and used frozen and unsent on the
# development scenes (gsclab.models.cosa_shared_prior, Orbit-L), against O3 (E023).
#   STAGE=trial scripts/train/tmux_run.sh e041 scripts/train/queue_E041.sh     # the trial only
#   scripts/train/tmux_run.sh e041 scripts/train/queue_E041.sh                 # trial (if not checked), then the rest
# Steps: trial (not used for the verdict) -> official Scaffold-GS 15K on the six DL3DV scenes -> the pretraining ->
# the nine development runs (lambda 0.002, 0.008, 0.0006). One job at a time beside the other queues: each waits for
# room (gsclab.gpuroom, checked twice 30 s apart), reserves it in logs/gpu_reservations/e041.json and is capped with
# GSCLAB_GPU_FRACTION. Resumable (finished steps are skipped).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
STAGE=${STAGE:-all}
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e041.json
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
        bc292846ddda1896ed49dca9adb6d12b997a84846b53e4b4d13d150dbd4ae123)
LAMBDAS=(0.0006 0.002 0.008 0.0006 0.002 0.008)          # round robin in list order: two scenes per lambda
PD=(model.orbit_linear=true model.dict_entries=128 model.dict_dim=32 model.dict_hidden=64)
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
        ../../.venv/bin/python -m gsclab.capped --gpu-fraction "$(fraction "${gb}")" --threads 4 "${module}" "$@")
}

# ---------------------------------------------------------------- trial (not used for the verdict)
TRIAL=outputs/E041/_trial
if [[ ! -f "${TRIAL}/checked" ]]; then
    reserve 4
    echo "[$(date -u +%FT%T)] E041 trial starts"
    scaffolds=()
    for scene in "${SCENES[@]:0:2}"; do
        out="${ROOT}/${TRIAL}/scaffold/${scene:0:16}"
        [[ -f "${out}/point_cloud/iteration_600/extra_params.pt" ]] || cosa 4 gsclab.models.scaffold_shared \
            config/scaffold15k_mipnerf360.yaml "data.root=${DL3DV}" "data.scene=${scene}" "data.model_path=${out}" \
            data.resolution=4 data.data_device=cpu model.physical_voxel_size=0.0 train.iterations=600
        scaffolds+=("${out}/point_cloud/iteration_600")
    done
    [[ -f "${TRIAL}/pretrain/results.json" ]] || cosa 4 gsclab.models.cosa_prior_pretrain config/codec30k_mipnerf360.yaml \
        "${PD[@]}" model.physical_voxel_size=0.0 data.resolution=4 train.iterations=600 \
        "train.offset_mask_prune_iterations=[400]" train.log_interval=100 \
        "pretrain.sources=$(list "${DL3DV}/${SCENES[0]}" "${DL3DV}/${SCENES[1]}")" \
        "pretrain.scaffolds=$(list "${scaffolds[@]}")" "pretrain.lambdas=[0.002,0.008]" \
        "data.model_path=${ROOT}/${TRIAL}/pretrain"
    [[ -f "${TRIAL}/pretrain/shared_prior.pt" ]] || { echo "[$(date -u +%FT%T)] E041 trial: no shared prior: stopping"; release; exit 1; }
    dev="${ROOT}/${TRIAL}/counter_quarter"
    [[ -f "${dev}/results.json" ]] || cosa 4 gsclab.models.cosa_shared_prior config/codec30k_mipnerf360.yaml "${PD[@]}" \
        "model.shared_prior=${ROOT}/${TRIAL}/pretrain/shared_prior.pt" "data.source_path=${ROOT}/data/mipnerf360/counter" \
        "data.scaffold_model=${ROOT}/outputs/scaffold15k/mipnerf360/counter/point_cloud/iteration_15000" \
        "data.model_path=${dev}" data.resolution=4 train.iterations=600 "train.offset_mask_prune_iterations=[400]" \
        train.lambda_rate=0.002 train.eval_interval=0
    release
    [[ -f "${dev}/results.json" ]] || { echo "[$(date -u +%FT%T)] E041 trial: the development run failed: stopping"; exit 1; }
    echo '{"module": "gsclab.models.cosa_shared_prior"}' > "${dev}/launch.json"
    for run in "${TRIAL}/pretrain/scenes/${SCENES[0]:0:16}" "${TRIAL}/pretrain/scenes/${SCENES[1]:0:16}" "${dev}"; do
        ledger_check "${run}" || { echo "[$(date -u +%FT%T)] E041 trial: ledger check failed (${run})"; exit 1; }
        CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${run}" \
            || { echo "[$(date -u +%FT%T)] E041 trial: decode_check failed (${run})"; exit 1; }
    done
    date -u +%FT%T > "${TRIAL}/checked"
    echo "[$(date -u +%FT%T)] E041 trial passed (pretraining, scenes coded without the prior, ledger and decode checks)"
fi
[[ ${STAGE} == trial ]] && { echo "[$(date -u +%FT%T)] E041 trial stage done"; exit 0; }

# ---------------------------------------------------------------- official Scaffold-GS 15K on the six DL3DV scenes
launch() {  # gb name module output [overrides...]
    local gb=$1 name=$2 module=$3 output=$4
    shift 4
    reserve "${gb}"
    echo "[$(date -u +%FT%T)] E041 ${name} starts (reserved ${gb} GB)"
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.launch \
        --exp E041 --name "${name}" --module "${module}" --output "${output}" "$@" \
        || echo "[$(date -u +%FT%T)] E041 ${name} failed"
    release
}
SCAFFOLDS=()
for scene in "${SCENES[@]}"; do
    out="${ROOT}/outputs/E041/scaffold15k/dl3dv/${scene:0:16}"
    SCAFFOLDS+=("${out}/point_cloud/iteration_15000")
    [[ -f "${out}/point_cloud/iteration_15000/extra_params.pt" ]] && continue
    launch 6.0 "dl3dv/${scene:0:16}/scaffold15k" gsclab.models.scaffold_shared "${out}" \
        --config config/scaffold15k_mipnerf360.yaml --job-type scaffold --tags "e041,dl3dv,scaffold" --no-ledger -- \
        "data.root=${DL3DV}" "data.scene=${scene}" data.data_device=cpu model.physical_voxel_size=0.0
    [[ -f "${out}/point_cloud/iteration_15000/extra_params.pt" ]] || { echo "[$(date -u +%FT%T)] E041 no Scaffold-GS for ${scene:0:16}: stopping"; exit 1; }
done

# ---------------------------------------------------------------- the pretraining (six scenes, 30K each)
PRIOR_DIR="${ROOT}/outputs/E041/pretrain/pd6"
SOURCES=()
for scene in "${SCENES[@]}"; do SOURCES+=("${DL3DV}/${scene}"); done
for gb in 9.0 11.0; do
    [[ -f "${PRIOR_DIR}/shared_prior.pt" && -f "${PRIOR_DIR}/results.json" ]] && break
    rm -rf "${PRIOR_DIR}"
    launch "${gb}" "pretrain/pd6" gsclab.models.cosa_prior_pretrain "${PRIOR_DIR}" \
        --config config/codec30k_mipnerf360.yaml --job-type pretrain --tags "e041,shared-prior,pretrain" --no-ledger -- \
        "${PD[@]}" model.physical_voxel_size=0.0 train.seed=0 \
        "pretrain.sources=$(list "${SOURCES[@]}")" "pretrain.scaffolds=$(list "${SCAFFOLDS[@]}")" \
        "pretrain.lambdas=$(list "${LAMBDAS[@]}")"
done
[[ -f "${PRIOR_DIR}/shared_prior.pt" ]] || { echo "[$(date -u +%FT%T)] E041 pretraining failed: stopping"; exit 1; }
for scene in "${SCENES[@]}"; do
    run="${PRIOR_DIR}/scenes/${scene:0:16}"
    ledger_check "${run}" && CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${run}"
done

# ---------------------------------------------------------------- the nine development runs
declare -A GB=([counter]=7.8 [kitchen]=9.0 [bonsai]=9.6)
for lam in 0.002 0.008 0.0006; do
    for scene in counter kitchen bonsai; do
        suffix=_ol_d128_pd6_seed0
        out=outputs/E041/mipnerf360/${scene}/shared_prior_lmb${lam}${suffix}
        [[ -f "${out}/results.json" ]] && continue
        reserve "${GB[$scene]}"
        echo "[$(date -u +%FT%T)] E041 PD ${scene} lambda ${lam} starts (reserved ${GB[$scene]} GB)"
        GSCLAB_GPU_FRACTION=$(fraction "${GB[$scene]}") .venv/bin/python -m gsclab.jobs cosa --dataset mipnerf360 \
            --scenes "${scene}" --exp E041 --variant shared_prior --lambdas "${lam}" --suffix "${suffix}" \
            --overrides "${PD[@]}" "model.shared_prior=${PRIOR_DIR}/shared_prior.pt" train.seed=0
        release
        [[ -f "${out}/results.json" ]] && CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}"
    done
done
echo "[$(date -u +%FT%T)] E041 queue done"
