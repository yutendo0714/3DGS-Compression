#!/usr/bin/env bash
# E072 (docs/experiments/E072_shared_render_own_opacity.md): the scene's own opacity MLP (official, trained and sent)
# with the shared set S128 (E035, frozen) and the scene's FiLM for the covariance and colour MLPs.
# Stage A: Scaffold-GS 15K on counter, kitchen and bonsai (gsclab.models.scaffold_film_own); stage B: the COSA float
# codec from it (gsclab.models.cosa_shared_film_own), lambda = 0.002, 0.008, 0.0006, seed 0 then seed 1, against
# SBF (E042, E043 part b) and O0 (E023, E043 part b). No gate: stage B always runs (pre-registered).
#   scripts/train/tmux_run.sh e072 scripts/train/queue_E072.sh
# A trial first (counter at 1/4 resolution: stage A 600 iterations, then stage B 600 iterations; ledger and
# decode checks). One job at a time beside the other queues: each waits for room (gsclab.gpuroom, checked twice
# 30 s apart), reserves it in logs/gpu_reservations/e072.json and is capped with GSCLAB_GPU_FRACTION.
# Resumable (finished steps are skipped).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e072.json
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
S128=${ROOT}/outputs/E035/shared/s128/shared_mlp.pt
OWN=("model.shared_mlp=${S128}" model.shared_film=true model.shared_own=opacity)
[[ -f "${S128}" ]] || { echo "[$(date -u +%FT%T)] E072: no shared set ${S128}: stopping"; exit 1; }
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

# ---------------------------------------------------------------- trial (not used for the verdict)
TRIAL=outputs/E072/_trial
if [[ ! -f "${TRIAL}/checked" ]]; then
    reserve 5
    echo "[$(date -u +%FT%T)] E072 trial starts"
    scaffold="${ROOT}/${TRIAL}/scaffold"
    [[ -f "${scaffold}/point_cloud/iteration_600/shared_mlp.json" ]] || { rm -rf "${scaffold}"; cosa 5 gsclab.models.scaffold_film_own \
        config/scaffold15k_mipnerf360.yaml "data.root=${ROOT}/data/mipnerf360" data.scene=counter "data.model_path=${scaffold}" \
        data.resolution=4 data.data_device=cpu train.iterations=600 "shared.mlp=${S128}" shared.film=true shared.own=opacity; }
    [[ -f "${scaffold}/point_cloud/iteration_600/shared_mlp.json" ]] || { echo "[$(date -u +%FT%T)] E072 trial: stage A failed: stopping"; release; exit 1; }
    dev="${ROOT}/${TRIAL}/codec"
    [[ -f "${dev}/results.json" ]] || { rm -rf "${dev}"; cosa 5 gsclab.models.cosa_shared_film_own config/codec30k_mipnerf360.yaml \
        "${OWN[@]}" "data.source_path=${ROOT}/data/mipnerf360/counter" \
        "data.scaffold_model=${scaffold}/point_cloud/iteration_600" "data.model_path=${dev}" data.resolution=4 \
        train.iterations=600 "train.offset_mask_prune_iterations=[400]" train.lambda_rate=0.002 train.eval_interval=0; }
    release
    [[ -f "${dev}/results.json" ]] || { echo "[$(date -u +%FT%T)] E072 trial: stage B failed: stopping"; exit 1; }
    echo '{"module": "gsclab.models.cosa_shared_film_own"}' > "${dev}/launch.json"
    ledger_check "${dev}" || { echo "[$(date -u +%FT%T)] E072 trial: ledger check failed"; exit 1; }
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${dev}" \
        || { echo "[$(date -u +%FT%T)] E072 trial: decode_check failed"; exit 1; }
    date -u +%FT%T > "${TRIAL}/checked"
    echo "[$(date -u +%FT%T)] E072 trial passed (stage A with the own opacity MLP, stage B from it, ledger and decode checks)"
fi

# ---------------------------------------------------------------- stage A: Scaffold-GS 15K, own opacity + S128 + FiLM
for scene in counter kitchen bonsai; do
    out=outputs/E072/scaffold15k_s128fo/mipnerf360/${scene}
    [[ -f "${out}/results.json" ]] && continue
    reserve 6.0
    echo "[$(date -u +%FT%T)] E072 A-S128FO ${scene} starts (reserved 6.0 GB)"
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 GSCLAB_GPU_FRACTION=$(fraction 6.0) .venv/bin/python -m gsclab.jobs scaffold \
        --dataset mipnerf360 --scenes "${scene}" --exp E072 --scaffold s128fo
    release
    [[ -f "${out}/results.json" ]] || { echo "[$(date -u +%FT%T)] E072 A-S128FO ${scene} failed: stopping"; exit 1; }
done
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.shared_render_own
echo "[$(date -u +%FT%T)] E072 stage A done"

# ---------------------------------------------------------------- stage B: COSA float, own opacity + S128 + the scene's FiLM
# First try at E042's amounts for these scenes; a run that stops without results is tried once more with 1.5 GB more.
declare -A GB=([counter]=7.8 [kitchen]=9.0 [bonsai]=9.6)
declare -A RETRY_GB=([counter]=9.3 [kitchen]=10.5 [bonsai]=11.1)
for seed in 0 1; do
    for lam in 0.002 0.008 0.0006; do
        for scene in counter kitchen bonsai; do
            out=outputs/E072/mipnerf360/${scene}/shared_film_own_lmb${lam}_s128fo_seed${seed}
            for gb in "${GB[$scene]}" "${RETRY_GB[$scene]}"; do
                [[ -f "${out}/results.json" ]] && break
                if [[ -d "${out}" ]]; then        # a run that stopped part way: keep its log, start it again
                    mkdir -p logs/failed_runs/E072
                    cp "${out}/stdout.log" "logs/failed_runs/E072/${scene}_lmb${lam}_seed${seed}_$(date -u +%H%M%S).log" 2>/dev/null
                    rm -rf "${out}"
                fi
                reserve "${gb}"
                echo "[$(date -u +%FT%T)] E072 SBO ${scene} lambda ${lam} seed ${seed} starts (reserved ${gb} GB)"
                GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.jobs cosa --dataset mipnerf360 \
                    --scenes "${scene}" --exp E072 --variant shared_film_own --scaffold s128fo --lambdas "${lam}" \
                    --suffix "_s128fo_seed${seed}" --overrides "${OWN[@]}" "train.seed=${seed}"
                release
            done
            [[ -f "${out}/results.json" ]] && CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}"
            CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.shared_render_own
        done
    done
done
echo "[$(date -u +%FT%T)] E072 queue done"
