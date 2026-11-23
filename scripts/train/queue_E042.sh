#!/usr/bin/env bash
# E042 (docs/experiments/E042_shared_render_film.md): the shared render MLP set S128 (E035, frozen) with a per-scene
# FiLM of its hidden layer. Stage A: Scaffold-GS 15K on counter, kitchen and bonsai (gsclab.models.scaffold_film),
# then G42a (gsclab.analysis.shared_render_film); only if it holds, stage B: the COSA float codec with S128 and the
# scene's FiLM (gsclab.models.cosa_shared_film), lambda = 0.002, 0.008, 0.0006, seed 0, against O0 (E023).
#   scripts/train/tmux_run.sh e042 scripts/train/queue_E042.sh
# A trial first (counter at 1/4 resolution: stage A 600 iterations, then stage B 600 iterations; ledger and
# decode checks). One job at a time beside the other queues: each waits for room (gsclab.gpuroom, checked twice
# 30 s apart), reserves it in logs/gpu_reservations/e042.json and is capped with GSCLAB_GPU_FRACTION.
# Resumable (finished steps are skipped).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e042.json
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
FILM=("model.shared_mlp=${S128}" model.shared_film=true)
[[ -f "${S128}" ]] || { echo "[$(date -u +%FT%T)] E042: no shared set ${S128}: stopping"; exit 1; }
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
TRIAL=outputs/E042/_trial
if [[ ! -f "${TRIAL}/checked" ]]; then
    reserve 5
    echo "[$(date -u +%FT%T)] E042 trial starts"
    scaffold="${ROOT}/${TRIAL}/scaffold"
    [[ -f "${scaffold}/point_cloud/iteration_600/shared_mlp.json" ]] || { rm -rf "${scaffold}"; cosa 5 gsclab.models.scaffold_film \
        config/scaffold15k_mipnerf360.yaml "data.root=${ROOT}/data/mipnerf360" data.scene=counter "data.model_path=${scaffold}" \
        data.resolution=4 data.data_device=cpu train.iterations=600 "shared.mlp=${S128}" shared.film=true; }
    [[ -f "${scaffold}/point_cloud/iteration_600/shared_mlp.json" ]] || { echo "[$(date -u +%FT%T)] E042 trial: stage A failed: stopping"; release; exit 1; }
    dev="${ROOT}/${TRIAL}/codec"
    [[ -f "${dev}/results.json" ]] || { rm -rf "${dev}"; cosa 5 gsclab.models.cosa_shared_film config/codec30k_mipnerf360.yaml \
        "${FILM[@]}" "data.source_path=${ROOT}/data/mipnerf360/counter" \
        "data.scaffold_model=${scaffold}/point_cloud/iteration_600" "data.model_path=${dev}" data.resolution=4 \
        train.iterations=600 "train.offset_mask_prune_iterations=[400]" train.lambda_rate=0.002 train.eval_interval=0; }
    release
    [[ -f "${dev}/results.json" ]] || { echo "[$(date -u +%FT%T)] E042 trial: stage B failed: stopping"; exit 1; }
    echo '{"module": "gsclab.models.cosa_shared_film"}' > "${dev}/launch.json"
    ledger_check "${dev}" || { echo "[$(date -u +%FT%T)] E042 trial: ledger check failed"; exit 1; }
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${dev}" \
        || { echo "[$(date -u +%FT%T)] E042 trial: decode_check failed"; exit 1; }
    date -u +%FT%T > "${TRIAL}/checked"
    echo "[$(date -u +%FT%T)] E042 trial passed (stage A with the FiLM, stage B from it, ledger and decode checks)"
fi

# ---------------------------------------------------------------- stage A: Scaffold-GS 15K with S128 + FiLM
for scene in counter kitchen bonsai; do
    out=outputs/E042/scaffold15k_s128f/mipnerf360/${scene}
    [[ -f "${out}/results.json" ]] && continue
    reserve 6.0
    echo "[$(date -u +%FT%T)] E042 A-S128F ${scene} starts (reserved 6.0 GB)"
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 GSCLAB_GPU_FRACTION=$(fraction 6.0) .venv/bin/python -m gsclab.jobs scaffold \
        --dataset mipnerf360 --scenes "${scene}" --exp E042 --scaffold s128f
    release
    [[ -f "${out}/results.json" ]] || { echo "[$(date -u +%FT%T)] E042 A-S128F ${scene} failed: stopping"; exit 1; }
done
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.shared_render_film
echo "[$(date -u +%FT%T)] E042 stage A done"
grep -q '"G42a": true' outputs/E042/G42a.json 2>/dev/null \
    || { echo "[$(date -u +%FT%T)] E042: G42a does not hold: stage B is not run (pre-registered)"; exit 0; }

# ---------------------------------------------------------------- stage B: COSA float with S128 + the scene's FiLM
# First try at E033's estimates for these scenes; a run that stops without results is tried once more with 1.5 GB more.
declare -A GB=([counter]=7.8 [kitchen]=9.0 [bonsai]=9.6)
declare -A RETRY_GB=([counter]=9.3 [kitchen]=10.5 [bonsai]=11.1)
for lam in 0.002 0.008 0.0006; do
    for scene in counter kitchen bonsai; do
        out=outputs/E042/mipnerf360/${scene}/shared_film_lmb${lam}_s128f_seed0
        for gb in "${GB[$scene]}" "${RETRY_GB[$scene]}"; do
            [[ -f "${out}/results.json" ]] && break
            if [[ -d "${out}" ]]; then        # a run that stopped part way: keep its log, start it again
                mkdir -p logs/failed_runs/E042
                cp "${out}/stdout.log" "logs/failed_runs/E042/${scene}_lmb${lam}_$(date -u +%H%M%S).log" 2>/dev/null
                rm -rf "${out}"
            fi
            reserve "${gb}"
            echo "[$(date -u +%FT%T)] E042 SBF ${scene} lambda ${lam} starts (reserved ${gb} GB)"
            GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.jobs cosa --dataset mipnerf360 \
                --scenes "${scene}" --exp E042 --variant shared_film --scaffold s128f --lambdas "${lam}" \
                --suffix _s128f_seed0 --overrides "${FILM[@]}" train.seed=0
            release
        done
        [[ -f "${out}/results.json" ]] && CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}"
        CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.shared_render_film
    done
done
echo "[$(date -u +%FT%T)] E042 queue done"
