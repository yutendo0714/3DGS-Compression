#!/usr/bin/env bash
# E078 (docs/experiments/E078_fcgs_extra_scaling.md): E069's FM (lambda 4e-4) scaled down in width (W128), in training
# scenes (D240) and up in steps (S160), seeds 0 and 1 (gsclab.fcgs_scale_train, configs/fcgs/e078.yaml):
#   1. the trial (outputs/E078/_trial, unlogged): width 128 on 240 training scenes for 300 steps at the full batch,
#      then the final evaluation (every part of the 20 dev scenes, full size); checks the run's config and results;
#   2. W128 s0, D240 s0, W128 s1, D240 s1, S160 s0, S160 s1 in outputs/E078/lmb0.0004/<arm>_seed<s>;
#   3. the block (gsclab.analysis.fcgs_scaling).
# One job at a time beside the other queues (gsclab.gpuroom, 4 GB as E069's FM, checked twice 30 s apart; reserved in
# logs/gpu_reservations/e078.json; capped with GSCLAB_GPU_FRACTION). A job that stops without results is tried once
# more. Resumable (a job whose results.json exists is skipped).
#   scripts/train/tmux_run.sh e078 scripts/train/queue_E078.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e078.json
CONFIG=${ROOT}/configs/fcgs/e078.yaml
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
job() {  # name, overrides...: one logged job (gsclab.launch), tried twice; 0 when its results exist
    local name=$1; shift
    local out="outputs/E078/${name}"
    for attempt in 1 2; do
        [[ -f "${out}/results.json" ]] && break
        reserve "${NEED}"
        echo "[$(date -u +%FT%T)] E078 ${name} starts (reserved ${NEED} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.launch --exp E078 \
            --name "${name}" --module gsclab.fcgs_scale_train --config "${CONFIG}" --output "${out}" --no-ledger \
            --tags "fcgs,scaling" -- "$@" < /dev/null
        release
    done
    [[ -f "${out}/results.json" ]]
}

# ---------------------------------------------------------------- 1. the trial (not used for anything)
TRIAL=${ROOT}/outputs/E078/_trial
if [[ ! -f "${TRIAL}/checked" ]]; then
    reserve "${NEED}"
    echo "[$(date -u +%FT%T)] E078 trial starts"
    mkdir -p "${TRIAL}"
    [[ -f "${TRIAL}/results.json" ]] || GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.capped \
        --gpu-fraction "$(fraction "${NEED}")" --threads 4 --report-peak gsclab.fcgs_scale_train "${CONFIG}" \
        "data.model_path=${TRIAL}" arm=FM seed=0 width=128 train_scenes=240 steps=300 dev_every=300 dev_scenes=1 \
        log_every=50 < /dev/null
    release
    .venv/bin/python - "${TRIAL}" <<'PY' || { echo "[$(date -u +%FT%T)] E078 trial: a check failed: stopping"; exit 1; }
import json
import sys
from pathlib import Path

import torch

trial = Path(sys.argv[1])
info = json.loads((trial / "results.json").read_text())["fcgs"]
curve = [json.loads(line) for line in (trial / "metrics.jsonl").read_text().splitlines() if line.strip()]
steps = [r for r in curve if "bits_per_gaussian" in r]
cfg = torch.load(trial / "checkpoint.pt", map_location="cpu", weights_only=False)["cfg"]
print("trial:", info["arm"], info["extra_parameters"], f"{info['train_seconds']} s for 300 steps",
      "first/last bits per Gaussian", round(steps[0]["bits_per_gaussian"], 3), round(steps[-1]["bits_per_gaussian"], 3),
      "dev scenes", len(info["dev"]), "config", {k: cfg[k] for k in ("width", "train_scenes", "steps")})
assert cfg["width"] == 128 and cfg["train_scenes"] == 240 and cfg["steps"] == 300 and len(info["dev"]) == 20
assert {s: info["extra_parameters"][s]["learnt"] for s in ("fea", "feq", "geo")} == {"fea": 559809, "feq": 477489, "geo": 336665}
PY
    date -u +%FT%T > "${TRIAL}/checked"
    echo "[$(date -u +%FT%T)] E078 trial passed (width 128, 240 scenes, 300 steps, final evaluation of the 20 dev scenes)"
fi

# ---------------------------------------------------------------- 2. the six runs (cheap ones first)
for spec in "W128 0 width=128" "D240 0 train_scenes=240" "W128 1 width=128" "D240 1 train_scenes=240" \
            "S160 0 steps=160000" "S160 1 steps=160000"; do
    read -r arm seed change <<< "${spec}"
    name="lmb0.0004/${arm}_seed${seed}"
    job "${name}" arm=FM lam=0.0004 seed=${seed} ${change} \
        || { echo "[$(date -u +%FT%T)] E078 ${name} failed twice: stopping"; exit 1; }
    echo "[$(date -u +%FT%T)] E078 ${name} done"
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_scaling
done

# ---------------------------------------------------------------- 3. the block
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_scaling
echo "[$(date -u +%FT%T)] E078 done"
