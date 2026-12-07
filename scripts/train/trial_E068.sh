#!/usr/bin/env bash
# E068's trial (docs/experiments/E068_final_evaluation.md), not used for any verdict and its numbers not read: the
# datasets the development never ran the A stage or the container on (tandt, deep_blending). For tandt/train and
# deep_blending/playroom, lambda 0.016, seed 0, O0 and O3: gsclab.anneal_run's job with 20 iterations at 1/4
# resolution, run directly without W&B (the anneal reported, the ledger and decode_check); then the container
# (gsclab.stack_recode --head p3 --exp E068 --no-wandb) on the two O3 trials (all its checks). The trial's run
# directories are removed afterwards; outputs/E068/_trial/checked is written when it passes. Run by the queue, or by
# hand as a short probe (gsclab.gpuroom then checks only the budget):
#   TRIAL_GB=4.5 scripts/train/trial_E068.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e068_trial.json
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
TRIAL=outputs/E068/_trial
MARK="${TRIAL}/checked"
declare -A SOURCES=(
    [train_O0]=outputs/E023/tandt/train/float_lmb0.016_seed0
    [train_O3]=outputs/E023/tandt/train/orbit_lmb0.016_rotsteps_seed0
    [playroom_O0]=outputs/E011/deep_blending/playroom/float_lmb0.016
    [playroom_O3]=outputs/E011/deep_blending/playroom/orbit_lmb0.016_rotsteps
)
KEYS=(train_O0 train_O3 playroom_O0 playroom_O3)
warm() {  # key: the source continued 20 iterations annealed to 1/100 at 1/4 resolution, as gsclab.anneal_run builds it
    local key=$1 out="${ROOT}/${TRIAL}/$1_A20"
    [[ -f "${out}/results.json" ]] && return 0
    rm -rf "${out}"
    local args=()
    mapfile -d '' args < <(.venv/bin/python - "${ROOT}/${SOURCES[$key]}" "${out}" <<'PY'
import sys
from pathlib import Path
from gsclab.anneal_run import command
source, out = Path(sys.argv[1]), Path(sys.argv[2])
cmd = command(source, "E068", out, iterations=20, anneal=0.01, extra=("data.resolution=4",))
for a in [cmd[cmd.index("--config") + 1], *cmd[cmd.index("--") + 1:], f"data.model_path={out}"]:
    sys.stdout.write(a + "\0")
PY
)
    [[ ${#args[@]} -gt 0 ]] || { echo "E068 trial: no job for ${key}"; return 1; }
    mkdir -p "${ROOT}/${TRIAL}/logs"
    (cd third_party/COSA-GS && PYTHONPATH="${ROOT}/src:$(pwd)" WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        ../../.venv/bin/python -m gsclab.capped --gpu-fraction "$(fraction "${TRIAL_GB}")" --threads 4 --report-peak \
        gsclab.models.warmstart "${args[@]}" < /dev/null) \
        > "${ROOT}/${TRIAL}/logs/${key}_A20.log" 2>&1
    grep -aE "peak GPU|Traceback|Error" "${ROOT}/${TRIAL}/logs/${key}_A20.log" | cut -c1-300
    local module
    module=$(.venv/bin/python -c "import json, sys; print(json.load(open(sys.argv[1]))['module'])" "${ROOT}/${SOURCES[$key]}/launch.json")
    [[ -d "${out}" ]] && echo "{\"module\": \"gsclab.models.warmstart\", \"overrides\": [\"warm.module=${module}\"]}" > "${out}/launch.json"
    return 0
}
ledger_check() {  # run dir: the ledger sums to the size; written as gsclab.launch writes it (the container reads it)
    .venv/bin/python - "$1" <<'PY'
import json
import sys
from pathlib import Path
from gsclab.bitstream import components, ledger_for_run
run = Path(sys.argv[1])
parts = ledger_for_run(run, int_codec=False)
assert sum(components(parts).values()) == len((run / "scene.bin").read_bytes())
(run / "ledger.json").write_text(json.dumps(parts, indent=2))
print(f"ledger OK: {run.name}")
PY
}
fail() { echo "[$(date -u +%FT%T)] E068 trial: $1: stopping"; exit 1; }
[[ -f "${MARK}" ]] && exit 0
reserve "${TRIAL_GB}"
echo "[$(date -u +%FT%T)] E068 trial starts"
for key in "${KEYS[@]}"; do
    warm "${key}"
done
for key in "${KEYS[@]}"; do
    out="${TRIAL}/${key}_A20"
    [[ -f "${out}/results.json" ]] || fail "${key} A20 did not finish"
    grep -q "Adam: keep; learning rates x 0.01 over 20 iterations" "${TRIAL}/logs/${key}_A20.log" || fail "${key} A20 did not report the anneal"
    ledger_check "${out}" || fail "${key} A20 ledger check"
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}" | sed 's/(max.*//' || fail "${key} A20 decode_check"
done
for key in train_O3 playroom_O3; do
    out="${ROOT}/${TRIAL}/${key}_A20"
    (cd third_party/COSA-GS && PYTHONPATH="${ROOT}/src:$(pwd)" WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        ../../.venv/bin/python -m gsclab.capped --gpu-fraction "$(fraction "${TRIAL_GB}")" --threads 4 --report-peak \
        gsclab.stack_recode --head p3 --exp E068 --no-wandb "${out}" < /dev/null) > "${ROOT}/${TRIAL}/logs/${key}_stack.log" 2>&1
    grep -aE "peak GPU|Traceback|Error" "${ROOT}/${TRIAL}/logs/${key}_stack.log" | cut -c1-300
    report="outputs/E068/E068/_trial/${key}_A20/stack_recode.json"
    [[ -f "${report}" ]] || fail "${key} container: no report"
    .venv/bin/python -c "import json, sys; r = json.load(open(sys.argv[1])); assert r['all_ok'], r['checks']; print(sys.argv[2], 'container checks OK, L =', r['levels'])" "${report}" "${key}" \
        || fail "${key} container checks"
done
release
rm -rf "${TRIAL}"/*_A20 outputs/E068/E068/_trial
date -u +%FT%T > "${MARK}"
echo "[$(date -u +%FT%T)] E068 trial passed (tandt and deep_blending: the A stage reported, ledger and decode checks; the container's checks)"
exit 0
