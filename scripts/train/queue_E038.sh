#!/usr/bin/env bash
# E038 (form 3 stage B; docs/experiments/E038_shared_render_codec.md): COSA float with the shared render MLP frozen and
# not sent (gsclab.models.cosa_shared), starting from E035's Scaffold-GS 15K with that set, on counter, kitchen and
# bonsai at lambda = 0.002, 0.008, 0.0006, seed 0. SHARED names the set (s32 or s128). E035's G35a failed; the run
# was decided on 2026-11-23 by the accuracy policy (docs/RESEARCH_PLAN.md section 6) with the set of the higher
# three-scene PSNR, s128. One job at a time beside the other queues, in its turn of configs/gpu_order.txt
# (gsclab.gpuroom, logs/gpu_reservations/e038.json, GSCLAB_GPU_FRACTION). A run that stops without results (an
# out-of-memory error) is tried once more with 1.5 GB more. Resumable: finished runs are skipped.
#   scripts/train/tmux_run.sh e038 env SHARED=s128 scripts/train/queue_E038.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
: "${SHARED:?set SHARED=s32 or s128, the set chosen by the rule of E035}"
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e038.json
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
trap 'rm -f "${RESERVATION}"' EXIT
MLP="$(pwd)/outputs/E035/shared/${SHARED}/shared_mlp.pt"
[[ -f "${MLP}" ]] || { echo "no ${MLP}"; exit 1; }
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
reserve() {
    until room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
declare -A GB=([counter]=7.8 [kitchen]=9.0 [bonsai]=9.6)
declare -A RETRY_GB=([counter]=9.3 [kitchen]=10.5 [bonsai]=11.1)
for lam in 0.002 0.008 0.0006; do
    for scene in counter kitchen bonsai; do
        out=outputs/E038/mipnerf360/${scene}/shared_lmb${lam}_${SHARED}_seed0
        [[ -f "${out}/results.json" ]] && continue
        scaffold="$(pwd)/outputs/E035/scaffold15k_${SHARED}/mipnerf360/${scene}/point_cloud/iteration_15000"
        [[ -f "${scaffold}/shared_mlp.json" ]] || { echo "no ${scaffold}"; exit 1; }
        for gb in "${GB[$scene]}" "${RETRY_GB[$scene]}"; do
            [[ -f "${out}/results.json" ]] && break
            if [[ -d "${out}" ]]; then        # a run that stopped part way: keep its log, start it again
                mkdir -p logs/failed_runs/E038
                cp "${out}/stdout.log" "logs/failed_runs/E038/${scene}_lmb${lam}_$(date -u +%H%M%S).log" 2>/dev/null
                rm -rf "${out}"
            fi
            reserve "${gb}"
            echo "[$(date -u +%FT%T)] E038 SB ${scene} lambda ${lam} starts (reserved ${gb} GB)"
            GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.launch --exp E038 \
                --name "mipnerf360/${scene}/shared_lmb${lam}_${SHARED}_seed0" --module gsclab.models.cosa_shared \
                --config config/codec30k_mipnerf360.yaml --output "${out}" --job-type codec \
                --tags "cosa-shared,mipnerf360,${scene},lmb${lam}" --float-codec -- \
                "data.source_path=$(pwd)/data/mipnerf360/${scene}" "data.scaffold_model=${scaffold}" \
                "train.lambda_rate=${lam}" "model.shared_mlp=${MLP}" train.seed=0
            rm -f "${RESERVATION}"
        done
        [[ -f "${out}/results.json" ]] && CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}"
        CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.shared_render_codec
    done
done
echo "[$(date -u +%FT%T)] E038 queue done"
