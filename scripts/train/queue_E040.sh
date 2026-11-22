#!/usr/bin/env bash
# E040 (docs/experiments/E040_warmstart_screen.md): procedure W, the warm-start screen, checked against Orbit-T's known
# full-training gain on playroom. From the official float runs (O0) of seeds 1 and 2 at lambda = 0.001, 0.004, 0.016,
# 5,000 more iterations as C (O0 continued), T (O3 from Q = I) and, from seed 1, C' (C with the camera-order seed 1).
# Trial first (not used for the verdict): K = 0 for C and T must reproduce the source's scene.bin bit for bit, and a
# K = 200 T run must pass the ledger and decode checks. One job at a time beside the other queues: each job waits for
# room (gsclab.gpuroom, checked twice 30 s apart), reserves it in logs/gpu_reservations/e040.json and is capped with
# GSCLAB_GPU_FRACTION (a run that fails at the cap is retried once with a larger one). Resumable.
#   scripts/train/tmux_run.sh e040 scripts/train/queue_E040.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e040.json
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
NEED=5.0
RETRY_NEED=7.0
K=5000
ORBIT=(model.orbit_rotation=true model.orbit_channel_steps=true)
DATA=data/deep_blending/playroom
SCAFFOLD=outputs/scaffold15k/deep_blending/playroom/point_cloud/iteration_15000
declare -A SOURCE=(
    [1_0.001]=outputs/E012/deep_blending/playroom/float_lmb0.001_seed1
    [1_0.004]=outputs/E011/deep_blending/playroom/float_lmb0.004_seed1
    [1_0.016]=outputs/E012/deep_blending/playroom/float_lmb0.016_seed1
    [2_0.001]=outputs/E012/deep_blending/playroom/float_lmb0.001_seed2
    [2_0.004]=outputs/E012/deep_blending/playroom/float_lmb0.004_seed2
    [2_0.016]=outputs/E012/deep_blending/playroom/float_lmb0.016_seed2
)

# ---------------------------------------------------------------- trial (playroom, lambda 0.004, source seed 1)
TRIAL=outputs/E040/_trial
trial_run() {  # name module iterations [overrides...]
    local name=$1 module=$2 iterations=$3
    shift 3
    [[ -f "${TRIAL}/${name}/results.json" ]] && return 0
    (cd third_party/COSA-GS && PYTHONPATH="$(pwd)/../../src:$(pwd)" WANDB_MODE=disabled ../../.venv/bin/python -m gsclab.capped \
        --gpu-fraction "$(fraction "${NEED}")" --threads 4 gsclab.models.warmstart config/codec30k_deep_blending.yaml \
        data.source_path="$(pwd)/../../${DATA}" data.scaffold_model="$(pwd)/../../${SCAFFOLD}" \
        data.model_path="$(pwd)/../../${TRIAL}/${name}" train.lambda_rate=0.004 train.seed=0 \
        warm.module="${module}" warm.source="${SOURCE[1_0.004]}" warm.iterations="${iterations}" "$@")
    echo "{\"module\": \"gsclab.models.warmstart\", \"overrides\": [\"warm.module=${module}\"]}" > "${TRIAL}/${name}/launch.json"
}
if [[ ! -f "${TRIAL}/checked" ]]; then
    reserve "${NEED}"
    echo "[$(date -u +%FT%T)] E040 trial starts"
    trial_run C0 scaffold_codec.train 0
    trial_run T0 gsclab.models.cosa_orbit 0 "${ORBIT[@]}"
    trial_run T200 gsclab.models.cosa_orbit 200 "${ORBIT[@]}"
    release
    for name in C0 T0; do
        cmp -s "${TRIAL}/${name}/scene.bin" "${SOURCE[1_0.004]}/scene.bin" \
            || { echo "[$(date -u +%FT%T)] E040 trial: ${name} (K = 0) is not the source's bitstream: stopping"; exit 1; }
    done
    for name in C0 T0 T200; do
        .venv/bin/python - "${TRIAL}/${name}" <<'PY' || { echo "[$(date -u +%FT%T)] E040 trial: ledger check failed"; exit 1; }
import sys
from pathlib import Path
from gsclab.bitstream import components, ledger_for_run
run = Path(sys.argv[1])
parts = ledger_for_run(run, int_codec=False)
assert sum(components(parts).values()) == len((run / "scene.bin").read_bytes())
print(f"trial ledger OK: {run.name} {parts['total']} B")
PY
    done
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${TRIAL}/T200" \
        || { echo "[$(date -u +%FT%T)] E040 trial: decode_check failed"; exit 1; }
    date -u +%FT%T > "${TRIAL}/checked"
    echo "[$(date -u +%FT%T)] E040 trial passed (K = 0 bit for bit, ledger and decode checks)"
fi

# ---------------------------------------------------------------- the fifteen runs
run_arm() {  # seed lambda arm module camera-seed [overrides...]
    local seed=$1 lam=$2 arm=$3 module=$4 camera=$5
    shift 5
    local suffix="_${arm}_src${seed}_k${K}"
    local out="outputs/E040/deep_blending/playroom/warm_lmb${lam}${suffix}"
    [[ -f "${out}/results.json" ]] && return 0
    for need in "${NEED}" "${RETRY_NEED}"; do
        reserve "${need}"
        echo "[$(date -u +%FT%T)] E040 ${arm} source seed ${seed} lambda ${lam} starts (reserved ${need} GB)"
        GSCLAB_GPU_FRACTION=$(fraction "${need}") .venv/bin/python -m gsclab.jobs cosa --dataset deep_blending \
            --scenes playroom --exp E040 --variant warm --lambdas "${lam}" --suffix "${suffix}" \
            --overrides warm.module="${module}" warm.source="${SOURCE[${seed}_${lam}]}" warm.iterations="${K}" \
            train.seed="${camera}" "$@"
        release
        [[ -f "${out}/results.json" ]] && break
        echo "[$(date -u +%FT%T)] E040 ${arm} source seed ${seed} lambda ${lam}: no results at ${need} GB"
        rm -rf "${out}"
    done
    [[ -f "${out}/results.json" ]] && CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}"
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.warmstart_screen
}
for seed in 1 2; do
    for lam in 0.004 0.001 0.016; do
        run_arm "${seed}" "${lam}" C scaffold_codec.train 0
        run_arm "${seed}" "${lam}" T gsclab.models.cosa_orbit 0 "${ORBIT[@]}"
    done
done
for lam in 0.004 0.001 0.016; do
    run_arm 1 "${lam}" Ccam1 scaffold_codec.train 1
done
echo "[$(date -u +%FT%T)] E040 queue done"
