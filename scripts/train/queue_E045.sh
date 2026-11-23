#!/usr/bin/env bash
# E045 (docs/experiments/E045_shared_prior_no_dict.md): E041's shared prior learnt without the dictionary (P6: the same
# six DL3DV scenes, E041's Scaffold-GS stages, lambda round robin, 30K, seed 0; gsclab.models.cosa_prior_pretrain with
# model.dict_entries=0), then used frozen and unsent on the development scenes (gsclab.models.cosa_shared_prior,
# Orbit-L), lambda = 0.002, 0.008, 0.0006, seeds 0 then 1. Compared with E041's PD (H45).
#   scripts/train/tmux_run.sh e045 scripts/train/queue_E045.sh
# One job at a time beside the other queues, in its turn of configs/gpu_order.txt (gsclab.gpuroom, checked twice
# 30 s apart; reserved in logs/gpu_reservations/e045.json; capped with GSCLAB_GPU_FRACTION). A job that stops
# without results is tried once more with more memory. Resumable (finished steps are skipped).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e045.json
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
        bc292846ddda1896ed49dca9adb6d12b997a84846b53e4b4d13d150dbd4ae123)      # E041's six scenes, same order
LAMBDAS=(0.0006 0.002 0.008 0.0006 0.002 0.008)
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
launch() {  # gb name module output [launch options and -- overrides...]
    local gb=$1 name=$2 module=$3 output=$4
    shift 4
    reserve "${gb}"
    echo "[$(date -u +%FT%T)] E045 ${name} starts (reserved ${gb} GB)"
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.launch \
        --exp E045 --name "${name}" --module "${module}" --output "${output}" "$@" \
        || echo "[$(date -u +%FT%T)] E045 ${name} failed"
    release
}

[[ -f outputs/E045/_trial/checked ]] || bash scripts/train/trial_E045.sh || { echo "[$(date -u +%FT%T)] E045 trial failed: stopping"; exit 1; }

# ---------------------------------------------------------------- the shared prior without the dictionary (six scenes, 30K each)
PRIOR_DIR="${ROOT}/outputs/E045/pretrain/p6"
SOURCES=() SCAFFOLDS=()
for scene in "${SCENES[@]}"; do
    SOURCES+=("${DL3DV}/${scene}")
    SCAFFOLDS+=("${ROOT}/outputs/E041/scaffold15k/dl3dv/${scene:0:16}/point_cloud/iteration_15000")
    [[ -f "${SCAFFOLDS[-1]}/extra_params.pt" ]] || { echo "[$(date -u +%FT%T)] E045: no Scaffold-GS ${SCAFFOLDS[-1]}: stopping"; exit 1; }
done
for gb in 7.0 9.0; do
    [[ -f "${PRIOR_DIR}/shared_prior.pt" && -f "${PRIOR_DIR}/results.json" ]] && break
    rm -rf "${PRIOR_DIR}"
    launch "${gb}" "pretrain/p6" gsclab.models.cosa_prior_pretrain "${PRIOR_DIR}" \
        --config config/codec30k_mipnerf360.yaml --job-type pretrain --tags "e045,shared-prior,no-dict,pretrain" --no-ledger -- \
        "${P[@]}" model.physical_voxel_size=0.0 train.seed=0 \
        "pretrain.sources=$(list "${SOURCES[@]}")" "pretrain.scaffolds=$(list "${SCAFFOLDS[@]}")" \
        "pretrain.lambdas=$(list "${LAMBDAS[@]}")"
done
[[ -f "${PRIOR_DIR}/shared_prior.pt" ]] || { echo "[$(date -u +%FT%T)] E045 pretraining failed: stopping"; exit 1; }
for scene in "${SCENES[@]}"; do
    run="${PRIOR_DIR}/scenes/${scene:0:16}"
    ledger_check "${run}" && CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${run}"
done

# ---------------------------------------------------------------- the development runs, seeds 0 then 1
declare -A GB=([counter]=7.8 [kitchen]=9.0 [bonsai]=9.6)
declare -A RETRY_GB=([counter]=9.3 [kitchen]=10.5 [bonsai]=11.1)
for seed in 0 1; do
    for lam in 0.002 0.008 0.0006; do
        for scene in counter kitchen bonsai; do
            suffix=_ol_p6_seed${seed}
            out=outputs/E045/mipnerf360/${scene}/shared_prior_lmb${lam}${suffix}
            for gb in "${GB[$scene]}" "${RETRY_GB[$scene]}"; do
                [[ -f "${out}/results.json" ]] && break
                if [[ -d "${out}" ]]; then        # a run that stopped part way: keep its log, start it again
                    mkdir -p logs/failed_runs/E045
                    cp "${out}/stdout.log" "logs/failed_runs/E045/${scene}_lmb${lam}_seed${seed}_$(date -u +%H%M%S).log" 2>/dev/null
                    rm -rf "${out}"
                fi
                reserve "${gb}"
                echo "[$(date -u +%FT%T)] E045 P ${scene} lambda ${lam} seed ${seed} starts (reserved ${gb} GB)"
                GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.jobs cosa --dataset mipnerf360 \
                    --scenes "${scene}" --exp E045 --variant shared_prior --lambdas "${lam}" --suffix "${suffix}" \
                    --overrides "${P[@]}" "model.shared_prior=${PRIOR_DIR}/shared_prior.pt" "train.seed=${seed}"
                release
            done
            [[ -f "${out}/results.json" ]] && CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}"
            CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.shared_prior_ablation
        done
    done
done
echo "[$(date -u +%FT%T)] E045 queue done"
