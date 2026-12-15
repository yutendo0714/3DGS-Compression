#!/usr/bin/env bash
# E080 (docs/experiments/E080_fcgs_joint_fea.md), phase 1 (dev, lambda 4e-4, seed 0): FCGS's fea transform learnt
# jointly with E069's extra component (gsclab.fcgs_joint_train, configs/fcgs/e080.yaml; fidelity from E079's reading):
#   0. waits (claiming no GPU room) until E079's probe has written outputs/E079/objective.json;
#   1. the trial (outputs/E080/_trial, unlogged): FDj for 300 steps at full size, its first visit the largest
#      training scene (a2c0202c8c9c, 9,992,906 Gaussians, parts kept on the CPU), and one dev scene measured;
#   2. E069's FM, FD, FDr, FR (seed 0) measured with the same code (not trained), in outputs/E080/phase1/<arm>_seed0;
#   3. FMj, FDj, FDrj, FRj (20,000 steps each) in outputs/E080/phase1/<arm>_seed0;
#   4. phase 1's block (gsclab.analysis.fcgs_joint).
# One job at a time beside the other queues (gsclab.gpuroom, NEED GB, checked twice 30 s apart; reserved in
# logs/gpu_reservations/e080.json; capped with GSCLAB_GPU_FRACTION). A job that stops without results is tried once
# more. Resumable (a job whose results.json exists is skipped).
#   scripts/train/tmux_run.sh e080 scripts/train/queue_E080.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e080.json
CONFIG=${ROOT}/configs/fcgs/e080.yaml
NEED=8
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
job() {  # name, overrides...: one logged job (gsclab.launch), tried twice; 0 when its results exist
    local name=$1; shift
    local out="outputs/E080/${name}"
    for attempt in 1 2; do
        [[ -f "${out}/results.json" ]] && break
        reserve "${NEED}"
        echo "[$(date -u +%FT%T)] E080 ${name} starts (reserved ${NEED} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.launch --exp E080 \
            --name "${name}" --module gsclab.fcgs_joint_train --config "${CONFIG}" --output "${out}" --no-ledger \
            --tags "fcgs,joint,h-e" -- "$@" < /dev/null
        release
    done
    [[ -f "${out}/results.json" ]]
}

# ---------------------------------------------------------------- 0. E079's reading first
until [[ -f "${ROOT}/outputs/E079/objective.json" ]]; do
    echo "[$(date -u +%FT%T)] E080 waits for E079's objective.json (no GPU claimed)"
    sleep 1800
done

# ---------------------------------------------------------------- 1. the trial (not used for anything)
TRIAL=${ROOT}/outputs/E080/_trial
if [[ ! -f "${TRIAL}/checked" ]]; then
    reserve "${NEED}"
    echo "[$(date -u +%FT%T)] E080 trial starts"
    mkdir -p "${TRIAL}"
    [[ -f "${TRIAL}/results.json" ]] || GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.capped \
        --gpu-fraction "$(fraction "${NEED}")" --threads 4 --report-peak gsclab.fcgs_joint_train "${CONFIG}" \
        "data.model_path=${TRIAL}" arm=FDj seed=0 steps=300 first_scene=a2c0202c8c9c dev_every=300 dev_scenes=1 \
        final_eval=false < /dev/null
    release
    .venv/bin/python - "${TRIAL}" <<'PY' || { echo "[$(date -u +%FT%T)] E080 trial: a check failed: stopping"; exit 1; }
import json
import math
import sys
from pathlib import Path
trial = Path(sys.argv[1])
info = json.loads((trial / "results.json").read_text())["fcgs_joint"]
rows = [json.loads(line) for line in (trial / "metrics.jsonl").read_text().splitlines() if line.strip()]
steps = [r for r in rows if "loss" in r]
dev = [r for r in rows if "test_dev_objective" in r]
print("trial:", info["arm"], info["fidelity"], info["trained_parameters"], f"{info['train_seconds']} s for 300 steps",
      "first/last loss", round(steps[0]["loss"], 6), round(steps[-1]["loss"], 6), "bits per Gaussian",
      round(steps[0]["bits_per_gaussian"], 2), round(steps[-1]["bits_per_gaussian"], 2), "dev", dev[-1])
assert len(steps) == 6 and all(math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]) for r in steps) and dev
PY
    date -u +%FT%T > "${TRIAL}/checked"
    echo "[$(date -u +%FT%T)] E080 trial passed (FDj 300 steps from the largest training scene, one dev scene)"
fi

# ---------------------------------------------------------------- 2. E069's runs measured, 3. the joint runs
for arm in FM FD FDr FR FMj FDj FDrj FRj; do
    name="phase1/${arm}_seed0"
    job "${name}" arm=${arm} lam=0.0004 seed=0 \
        || { echo "[$(date -u +%FT%T)] E080 ${name} failed twice: stopping"; exit 1; }
    echo "[$(date -u +%FT%T)] E080 ${name} done"
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_joint
done

# ---------------------------------------------------------------- 4. phase 1's block
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_joint
echo "[$(date -u +%FT%T)] E080 phase 1 done"
