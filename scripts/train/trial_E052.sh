#!/usr/bin/env bash
# E052's trial (docs/experiments/E052_end_of_training.md), not used for any verdict: at 1/4 resolution,
#   a source: O3 on counter for 600 iterations with the final offset-mask prune at 300 (the state after the last
#   prune, as the 30,000-iteration sources are);
#   C0: warm.optimizer=keep and K = 0 must reproduce the source's scene.bin bit for bit;
#   C100 and A100: K = 100 with warm.optimizer=keep and warm.eval_interval=50 (records every 50), at the final
#   learning rates (C) and annealed to 1/100 (A, warm.anneal=0.01): A's learning rates must be 0.1 times C's at
#   iteration 650 and 0.01 times at 700 (every group), each must have its one intermediate evaluation (650), and
#   both must pass the ledger and decode checks.
# Writes outputs/E052/_trial/checked when it passes. Run by the queue, or by hand as a short probe (gsclab.gpuroom
# then checks only the budget):
#   TRIAL_GB=4.5 scripts/train/trial_E052.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e052_trial.json
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
trap 'rm -f "${RESERVATION}"' EXIT
TRIAL_GB=${TRIAL_GB:-4.5}
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
reserve() {
    until room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
ROOT=$(pwd)
TRIAL=outputs/E052/_trial
O3=(model.orbit_rotation=true model.orbit_channel_steps=true)
COUNTER=("data.source_path=${ROOT}/data/mipnerf360/counter"
         "data.scaffold_model=${ROOT}/outputs/scaffold15k/mipnerf360/counter/point_cloud/iteration_15000"
         train.lambda_rate=0.002 data.resolution=4 "train.offset_mask_prune_iterations=[300]" train.log_interval=50)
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
schedule_check() {  # C100 A100: every group's learning rate, A over C, at 650 and 700; one evaluation at 650 in each
    CUDA_VISIBLE_DEVICES= .venv/bin/python - "$1" "$2" <<'PY'
import json
import sys
from pathlib import Path
def rows(run):
    return [json.loads(line) for line in (Path(run) / "metrics.jsonl").read_text().splitlines() if line.strip()]
c, a = rows(sys.argv[1]), rows(sys.argv[2])
for run in (c, a):
    tests = [r["iteration"] for r in run if "test_psnr" in r]
    assert tests == [650, 700], f"evaluations at {tests}, expected [650, 700]"
keys = ("codec_lr", "anchor_latent_lr")
for it, expected in ((650, 0.1), (700, 0.01)):
    rc = next(r for r in c if r.get("iteration") == it and "codec_lr" in r)
    ra = next(r for r in a if r.get("iteration") == it and "codec_lr" in r)
    for k in keys:
        ratio = ra[k] / rc[k]
        print(f"schedule check: {k} at {it}: A / C = {ratio:.5f} (expected {expected})")
        assert abs(ratio / expected - 1) < 1e-3, f"{k} at {it}: {ratio}"
print("schedule check OK")
PY
}
lr_groups_check() {  # A100: the annealed factor on every group, from the warm run's own log line
    grep -q "Adam: keep; learning rates x 0.01 over 100 iterations" "$1/stdout.log" 2>/dev/null \
        || grep -q "Adam: keep; learning rates x 0.01 over 100 iterations" "$1/trial.log"
}
cosa() {  # gb log module [args...]: a direct (unlogged) trial job in COSA's folder
    local gb=$1 log=$2 module=$3
    shift 3
    mkdir -p "$(dirname "${log}")"
    (cd third_party/COSA-GS && PYTHONPATH="${ROOT}/src:$(pwd)" WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        ../../.venv/bin/python -m gsclab.capped --gpu-fraction "$(fraction "${gb}")" --threads 4 --report-peak "${module}" "$@") \
        2>&1 | tee "${log}" | grep -aE "peak|warmstart|Error|error" | cut -c1-300
}
warm() {  # name iterations anneal eval_interval: a continuation of the trial source as O3
    local name=$1 out="${ROOT}/${TRIAL}/$1"
    [[ -f "${out}/results.json" ]] && return 0
    rm -rf "${out}"
    cosa "${TRIAL_GB}" "${ROOT}/${TRIAL}/logs/${name}.log" gsclab.models.warmstart config/codec30k_mipnerf360.yaml \
        "${O3[@]}" "${COUNTER[@]}" train.seed=0 "data.model_path=${out}" warm.module=gsclab.models.cosa_orbit \
        "warm.source=${ROOT}/${TRIAL}/source" "warm.iterations=$2" warm.optimizer=keep "warm.anneal=$3" \
        "warm.eval_interval=$4"
    [[ -f "${out}/results.json" ]] && cp "${ROOT}/${TRIAL}/logs/${name}.log" "${out}/trial.log"
    echo '{"module": "gsclab.models.warmstart", "overrides": ["warm.module=gsclab.models.cosa_orbit"]}' > "${out}/launch.json"
}
[[ -f "${TRIAL}/checked" ]] && exit 0
reserve "${TRIAL_GB}"
echo "[$(date -u +%FT%T)] E052 trial starts"
src="${ROOT}/${TRIAL}/source"
[[ -f "${src}/results.json" ]] || { rm -rf "${src}"; cosa "${TRIAL_GB}" "${ROOT}/${TRIAL}/logs/source.log" \
    gsclab.models.cosa_orbit config/codec30k_mipnerf360.yaml "${O3[@]}" "${COUNTER[@]}" train.iterations=600 \
    train.eval_interval=0 train.seed=0 "data.model_path=${src}"; }
[[ -f "${src}/checkpoints/final.pt" ]] || { echo "[$(date -u +%FT%T)] E052 trial: no source: stopping"; release; exit 1; }
echo '{"module": "gsclab.models.cosa_orbit"}' > "${src}/launch.json"
warm C0 0 1 0
warm C100 100 1 50
warm A100 100 0.01 50
release
for name in C0 C100 A100; do
    [[ -f "${TRIAL}/${name}/results.json" ]] || { echo "[$(date -u +%FT%T)] E052 trial: ${name} failed: stopping"; exit 1; }
done
cmp -s "${TRIAL}/C0/scene.bin" "${src}/scene.bin" \
    || { echo "[$(date -u +%FT%T)] E052 trial: C0 (K = 0, Adam kept) is not the source's bitstream: stopping"; exit 1; }
echo "C0 reproduces the source's scene.bin bit for bit"
schedule_check "${TRIAL}/C100" "${TRIAL}/A100" || { echo "[$(date -u +%FT%T)] E052 trial: schedule check failed: stopping"; exit 1; }
lr_groups_check "${TRIAL}/A100" || { echo "[$(date -u +%FT%T)] E052 trial: A100 did not report the anneal: stopping"; exit 1; }
for run in "${src}" "${TRIAL}/C100" "${TRIAL}/A100"; do
    ledger_check "${run}" || { echo "[$(date -u +%FT%T)] E052 trial: ledger check failed (${run})"; exit 1; }
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${run}" \
        || { echo "[$(date -u +%FT%T)] E052 trial: decode_check failed (${run})"; exit 1; }
done
date -u +%FT%T > "${TRIAL}/checked"
echo "[$(date -u +%FT%T)] E052 trial passed (K = 0 with Adam kept bit for bit; the anneal's factor 0.1 at 650 and 0.01 at 700; one intermediate evaluation; ledger and decode checks)"
exit 0
