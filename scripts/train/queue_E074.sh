#!/usr/bin/env bash
# E074 (docs/experiments/E074_fcgs_geo_context.md), phase 1 (exploration, not judged): FCGS's geo stream with channel
# groups and the decoded positions' geometry in E069's extra component (MLP form), geo alone trained, lambda 4e-4,
# seed 0, 80,000 steps (configs/fcgs/e074.yaml), every dev scene's geo bits at the end (gsclab.fcgs_geo_train):
#   1. the trial (outputs/E074/_trial, unlogged): G3e (cc8 + geometry: every new part) for 300 steps at the full batch
#      and full parts, one dev part measured, then its decode check on one dev scene's first part (symbols, spatial
#      contexts and geometry features as the encoder's);
#   2. the six arms G0 G1 G1e G2 G3 G3e, one at a time, in outputs/E074/explore/lmb0.0004/<arm>_seed0.
# One job at a time beside the other queues (gsclab.gpuroom, 4 GB, checked twice 30 s apart; reserved in
# logs/gpu_reservations/e074.json; capped with GSCLAB_GPU_FRACTION). A job that stops without results is tried once
# more. Resumable (a job whose results.json exists is skipped).
#   scripts/train/tmux_run.sh e074 scripts/train/queue_E074.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e074.json
CONFIG=${ROOT}/configs/fcgs/e074.yaml
NEED=4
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
direct() {  # out, overrides...: the module itself (unlogged, the trial), capped, with its peak
    local out=$1; shift
    mkdir -p "${out}"
    GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_MODE=disabled \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.capped \
        --gpu-fraction "$(fraction "${NEED}")" --threads 4 --report-peak gsclab.fcgs_geo_train "${CONFIG}" \
        "data.model_path=${out}" "$@" < /dev/null
}

# ---------------------------------------------------------------- 1. the trial (not used for anything)
TRIAL=${ROOT}/outputs/E074/_trial
if [[ ! -f "${TRIAL}/checked" ]]; then
    reserve "${NEED}"
    echo "[$(date -u +%FT%T)] E074 trial starts"
    [[ -f "${TRIAL}/train/results.json" ]] || direct "${TRIAL}/train" arm=G3e lam=0.0004 seed=0 steps=300 \
        dev_every=300 dev_scenes=1 log_every=50 final_eval=false
    [[ -f "${TRIAL}/train/results.json" ]] || { echo "[$(date -u +%FT%T)] E074 trial: training failed: stopping"; release; exit 1; }
    [[ -f "${TRIAL}/decode/results.json" ]] || direct "${TRIAL}/decode" arm=G3e lam=0.0004 seed=0 mode=decode_check \
        "checkpoint=${TRIAL}/train/checkpoint.pt" dev_scenes=1
    release
    .venv/bin/python - "${TRIAL}" <<'PY' || { echo "[$(date -u +%FT%T)] E074 trial: a check failed: stopping"; exit 1; }
import json
import sys
from pathlib import Path
trial = Path(sys.argv[1])
train = json.loads((trial / "train" / "results.json").read_text())["fcgs_geo"]
curve = [json.loads(line) for line in (trial / "train" / "metrics.jsonl").read_text().splitlines() if line.strip()]
steps = [r for r in curve if "bits_geo" in r]
check = json.loads((trial / "decode" / "results.json").read_text())["fcgs_geo"]
print("trial train:", train["arm"], train["groups"], train["geometry"], train["extra_parameters"],
      f"{train['train_seconds']} s for 300 steps", "first/last geo bits per Gaussian",
      round(steps[0]["bits_geo"], 3), round(steps[-1]["bits_geo"], 3))
print("trial decode check:", check["dev"])
assert check["all_equal"], "decode check: not exact"
PY
    date -u +%FT%T > "${TRIAL}/checked"
    echo "[$(date -u +%FT%T)] E074 trial passed (G3e: 300 steps at full size, a dev part, the decode check exact)"
fi

# ---------------------------------------------------------------- 2. the six arms
for arm in G0 G1 G1e G2 G3 G3e; do
    name="explore/lmb0.0004/${arm}_seed0"
    out="outputs/E074/${name}"
    for attempt in 1 2; do
        [[ -f "${out}/results.json" ]] && break
        reserve "${NEED}"
        echo "[$(date -u +%FT%T)] E074 ${name} starts (reserved ${NEED} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.launch --exp E074 \
            --name "${name}" --module gsclab.fcgs_geo_train --config "${CONFIG}" --output "${out}" --no-ledger \
            --tags fcgs,geo-context,explore -- arm=${arm} lam=0.0004 seed=0 < /dev/null
        release
    done
    if [[ -f "${out}/results.json" ]]; then
        echo "[$(date -u +%FT%T)] E074 ${name} done"
    else
        echo "[$(date -u +%FT%T)] E074 ${name} failed twice: stopping"
        exit 1
    fi
done
echo "[$(date -u +%FT%T)] E074 queue done"
