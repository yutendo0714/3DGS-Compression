#!/usr/bin/env bash
# E033 (dictionary context, form 1; docs/experiments/E033_dict_context.md): a trial, then OD = O3 + DCAE's dictionary
# cross-attention (N = 64, d = 16) on counter, kitchen and bonsai at lambda = 0.002, 0.008, 0.0006, seed 0.
# One job at a time beside the E032 pool (as queue_E031.sh): each job starts when its need fits next to the pool's
# reservations and the GPU's reported use (gsclab.gpuroom, checked twice 30 s apart), reserves it in
# logs/gpu_reservations/e033.json while it runs, and is capped with GSCLAB_GPU_FRACTION (the trial: gsclab.capped).
# Resumable: gsclab.jobs skips finished runs; the trial is skipped once its results exist.
#   scripts/train/tmux_run.sh e033 scripts/train/queue_E033.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e033.json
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
DICT=(model.orbit_rotation=true model.orbit_channel_steps=true model.dict_entries=64 model.dict_dim=16 model.dict_hidden=32)

TRIAL=outputs/E033/_trial/counter_quarter
if [[ ! -f "${TRIAL}/results.json" ]]; then
    reserve 5
    echo "[$(date -u +%FT%T)] E033 trial starts"
    (cd third_party/COSA-GS && PYTHONPATH="$(pwd)/../../src:$(pwd)" WANDB_MODE=disabled ../../.venv/bin/python -m gsclab.capped \
        --gpu-fraction "$(fraction 5)" --threads 4 gsclab.models.cosa_orbit_dict config/codec30k_mipnerf360.yaml \
        data.source_path="$(pwd)/../../data/mipnerf360/counter" \
        data.scaffold_model="$(pwd)/../../outputs/scaffold15k/mipnerf360/counter/point_cloud/iteration_15000" \
        data.model_path="$(pwd)/../../${TRIAL}" data.resolution=4 train.iterations=1500 "train.offset_mask_prune_iterations=[1000]" \
        train.lambda_rate=0.002 "${DICT[@]}")
    release
    [[ -f "${TRIAL}/results.json" ]] || { echo "[$(date -u +%FT%T)] E033 trial failed: stopping"; exit 1; }
    echo '{"module": "gsclab.models.cosa_orbit_dict"}' > "${TRIAL}/launch.json"
    .venv/bin/python - "${TRIAL}" <<'PY' || { echo "[$(date -u +%FT%T)] E033 trial: ledger check failed"; exit 1; }
import sys
from pathlib import Path
from gsclab.bitstream import components, ledger_for_run
run = Path(sys.argv[1])
parts = ledger_for_run(run, int_codec=False)
assert sum(components(parts).values()) == len((run / "scene.bin").read_bytes())
print("trial ledger OK:", parts["total"], "B")
PY
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${TRIAL}" || { echo "[$(date -u +%FT%T)] E033 trial: decode_check failed"; exit 1; }
fi

declare -A GB=([counter]=7.8 [kitchen]=9.0 [bonsai]=9.6)
for scene in counter kitchen bonsai; do
    for lam in 0.002 0.008 0.0006; do
        out=outputs/E033/mipnerf360/${scene}/orbit_dict_lmb${lam}_rotsteps_d64_seed0
        [[ -f "${out}/results.json" ]] && continue
        reserve "${GB[$scene]}"
        echo "[$(date -u +%FT%T)] E033 OD ${scene} lambda ${lam} starts (reserved ${GB[$scene]} GB)"
        GSCLAB_GPU_FRACTION=$(fraction "${GB[$scene]}") .venv/bin/python -m gsclab.jobs cosa --dataset mipnerf360 \
            --scenes "${scene}" --exp E033 --variant orbit_dict --lambdas "${lam}" --suffix _rotsteps_d64_seed0 \
            --overrides "${DICT[@]}" train.seed=0
        release
        [[ -f "${out}/results.json" ]] && CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}"
        CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.dict_context
    done
done
echo "[$(date -u +%FT%T)] E033 queue done"
