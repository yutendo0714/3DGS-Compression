#!/usr/bin/env bash
# E035 stage A (docs/experiments/E035_shared_render.md): render MLPs shared across scenes.
# 1. learn the shared sets on 8 DL3DV scenes at once (S32, then S128; gsclab.models.scaffold_shared_pretrain);
# 2. Scaffold-GS 15K on the development scenes with a set frozen (A-R32: a random width-32 set; A-S32; A-S128).
#    The training images stay on the CPU (data.data_device=cpu; the official config keeps them on the GPU, about
#    5 GB for these scenes, which the 6 GB cap does not hold). Placement only: the computation is the same.
# One job at a time beside the other queues: each starts when its need fits next to the reservations and the GPU's
# reported use (gsclab.gpuroom, checked twice 30 s apart), reserves it in logs/gpu_reservations/e035.json while it
# runs, and is capped with GSCLAB_GPU_FRACTION. Resumable: gsclab.launch skips finished runs.
#   scripts/train/tmux_run.sh e035 scripts/train/queue_E035.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e035.json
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
launch() {   # launch <gb> <name> <module> <output> [overrides...]
    local gb=$1 name=$2 module=$3 output=$4; shift 4
    [[ -f "${output}/results.json" ]] && return 0
    reserve "${gb}"
    echo "[$(date -u +%FT%T)] E035 ${name} starts (reserved ${gb} GB)"
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.launch --exp E035 --name "${name}" \
        --module "${module}" --config config/scaffold15k_mipnerf360.yaml --output "${output}" --job-type scaffold \
        --tags "e035,shared-render" --no-ledger -- "$@" \
        || echo "[$(date -u +%FT%T)] E035 ${name} failed"
    release
}
DL3DV=/datasets/DL3DV
SCENES="[${DL3DV}/074b65972001df859504b51561de914b800856c49debd41ded904ed1b2e196bd"
SCENES+=",${DL3DV}/43975facb299a5806ef8dff56bef08a7992c23fc6246aff203e1894b8c56a334"
SCENES+=",${DL3DV}/6fbb0354e2b939279dfe3e25a1d94217e9daa94da7377efeb0a39ded1dfe27ad"
SCENES+=",${DL3DV}/9689fea83d4cb285a0c58c9fa4fab8d6bc7c24ccd304b40a1f6dd894856ea1fe"
SCENES+=",${DL3DV}/a9b62a7796b03c591b1cf55f4dcd7b26e39853eb4ab9c1ea7143785a269feeee"
SCENES+=",${DL3DV}/bc292846ddda1896ed49dca9adb6d12b997a84846b53e4b4d13d150dbd4ae123"
SCENES+=",${DL3DV}/bd0f9df661fc4a9fb14fa4283c929030ecf92bda6e774ea679f7c3298158970e"
SCENES+=",${DL3DV}/c54e29f37afa1e39674e91579ec6738eb24ca300acc7c50b5ab02b0f626d8569]"
PRETRAIN_GB=${PRETRAIN_GB:-9.0}
SCAFFOLD_GB=${SCAFFOLD_GB:-6.0}
OUT=outputs/E035

for hidden in 32 128; do
    launch "${PRETRAIN_GB}" "shared/s${hidden}" gsclab.models.scaffold_shared_pretrain "${OUT}/shared/s${hidden}" \
        model.physical_voxel_size=0.0 "pretrain.scenes=${SCENES}" "pretrain.hidden=${hidden}"
done
for arm in r32 s32 s128; do
    case ${arm} in
        r32) extra=(shared.random_hidden=32 shared.random_seed=0) ;;
        *) extra=("shared.mlp=$(pwd)/${OUT}/shared/${arm}/shared_mlp.pt")
           [[ -f "${OUT}/shared/${arm}/shared_mlp.pt" ]] || { echo "[$(date -u +%FT%T)] E035 no ${arm} set: skipped"; continue; } ;;
    esac
    for scene in counter kitchen bonsai; do
        launch "${SCAFFOLD_GB}" "mipnerf360/${scene}/scaffold_${arm}" gsclab.models.scaffold_shared \
            "${OUT}/scaffold15k_${arm}/mipnerf360/${scene}" "data.root=$(pwd)/data/mipnerf360" "data.scene=${scene}" \
            data.data_device=cpu "${extra[@]}"
    done
done
.venv/bin/python -m gsclab.analysis.shared_render
echo "[$(date -u +%FT%T)] E035 stage A done"
