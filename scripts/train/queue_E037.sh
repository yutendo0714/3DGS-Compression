#!/usr/bin/env bash
# E037 (DCAE's entropy model in COSA: feature slices decoded in order, with and without the dictionary;
# docs/experiments/E037_feature_slices.md): a trial, then OS (4 slices) and OSD (4 slices + dictionary) on counter,
# kitchen and bonsai at lambda = 0.002, 0.008, 0.0006, seed 0, in that order of rates.
# Starts after E035's stage A (the GPU slot it uses). One job at a time beside the other queues: each starts when
# its need fits next to the reservations and the GPU's reported use (gsclab.gpuroom, checked twice 30 s apart),
# reserves it in logs/gpu_reservations/e037.json while it runs, and is capped with GSCLAB_GPU_FRACTION.
# Resumable: gsclab.jobs skips finished runs; the trial is skipped once its results exist.
#   scripts/train/tmux_run.sh e037 scripts/train/queue_E037.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e037.json
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
trap 'rm -f "${RESERVATION}"' EXIT
until grep -q "E035 stage A done" logs/e035.log 2>/dev/null; do sleep 300; done
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
reserve() {
    until room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
ORBIT=(model.orbit_rotation=true model.orbit_channel_steps=true)
OS=("${ORBIT[@]}" model.feat_slices=4 model.slice_hidden=32)
OSD=("${OS[@]}" model.slice_dict_entries=64 model.slice_dict_dim=8 model.slice_dict_hidden=32)

TRIAL=outputs/E037/_trial/counter_quarter
if [[ ! -f "${TRIAL}/results.json" ]]; then
    rm -rf "${TRIAL}"                     # a trial that stopped part way (its output is in logs/e037.log)
    reserve 6.5
    echo "[$(date -u +%FT%T)] E037 trial starts"
    (cd third_party/COSA-GS && PYTHONPATH="$(pwd)/../../src:$(pwd)" WANDB_MODE=disabled ../../.venv/bin/python -m gsclab.capped \
        --gpu-fraction "$(fraction 6.5)" --threads 4 --report-peak gsclab.models.cosa_orbit_slices config/codec30k_mipnerf360.yaml \
        data.source_path="$(pwd)/../../data/mipnerf360/counter" \
        data.scaffold_model="$(pwd)/../../outputs/scaffold15k/mipnerf360/counter/point_cloud/iteration_15000" \
        data.model_path="$(pwd)/../../${TRIAL}" data.resolution=4 train.iterations=1500 "train.offset_mask_prune_iterations=[1000]" \
        train.lambda_rate=0.002 "${OSD[@]}")
    release
    [[ -f "${TRIAL}/results.json" ]] || { echo "[$(date -u +%FT%T)] E037 trial failed: stopping"; exit 1; }
    echo '{"module": "gsclab.models.cosa_orbit_slices"}' > "${TRIAL}/launch.json"
    .venv/bin/python - "${TRIAL}" <<'PY' || { echo "[$(date -u +%FT%T)] E037 trial: ledger check failed"; exit 1; }
import sys
from pathlib import Path
from gsclab.bitstream import components, ledger_for_run
run = Path(sys.argv[1])
parts = ledger_for_run(run, int_codec=False)
assert sum(components(parts).values()) == len((run / "scene.bin").read_bytes())
print("trial ledger OK:", parts["total"], "B")
PY
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${TRIAL}" || { echo "[$(date -u +%FT%T)] E037 trial: decode_check failed"; exit 1; }
fi

# First try at O3's estimate plus 1 GB (the slice heads recompute their activations in the backward pass); a run
# that stops without results (an out-of-memory error) is tried once more with 1.5 GB more.
declare -A GB=([counter]=7.8 [kitchen]=9.0 [bonsai]=9.6)
declare -A RETRY_GB=([counter]=9.3 [kitchen]=10.5 [bonsai]=11.1)
for lam in 0.002 0.008 0.0006; do
    for scene in counter kitchen bonsai; do
        for arm in OS OSD; do
            if [[ ${arm} == OS ]]; then suffix=_rotsteps_s4_seed0; overrides=("${OS[@]}");
            else suffix=_rotsteps_s4_d64_seed0; overrides=("${OSD[@]}"); fi
            out=outputs/E037/mipnerf360/${scene}/orbit_slices_lmb${lam}${suffix}
            for gb in "${GB[$scene]}" "${RETRY_GB[$scene]}"; do
                [[ -f "${out}/results.json" ]] && break
                if [[ -d "${out}" ]]; then        # a run that stopped part way: keep its log, start it again
                    mkdir -p logs/failed_runs/E037
                    cp "${out}/stdout.log" "logs/failed_runs/E037/${scene}_${arm}_lmb${lam}_$(date -u +%H%M%S).log" 2>/dev/null
                    rm -rf "${out}"
                fi
                reserve "${gb}"
                echo "[$(date -u +%FT%T)] E037 ${arm} ${scene} lambda ${lam} starts (reserved ${gb} GB)"
                GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.jobs cosa --dataset mipnerf360 \
                    --scenes "${scene}" --exp E037 --variant orbit_slices --lambdas "${lam}" --suffix "${suffix}" \
                    --overrides "${overrides[@]}" train.seed=0
                release
            done
            [[ -f "${out}/results.json" ]] && CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}"
            CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.feature_slices
        done
    done
done
echo "[$(date -u +%FT%T)] E037 queue done"
