#!/usr/bin/env bash
# E077 (docs/experiments/E077_fcgs_part_token.md), phase 1 (dev, lambda 4e-4; not judged): per-part tokens for
# E069's extra component (gsclab.fcgs_token_train, configs/fcgs/e077.yaml):
#   1. the trial (outputs/E077/_trial, unlogged): FDt (the heaviest form) for 300 steps at the full batch and full
#      parts, with one dev part measured with fitted tokens; then FMpT (E069's FM, seed 0) measured on every part of
#      the first dev scene (fitted tokens);
#   2. the post-hoc arms FMpT, FDpT, FDrpT (E069's checkpoints, seeds 0 and 1): every part of the 20 dev scenes, with
#      fitted tokens (mode=evaluate scene_set=dev coded=false), in outputs/E077/explore/lmb0.0004/<arm>_seed<s>;
#   3. FMt, seed 0: 80,000 steps, then every dev part with fitted tokens, in outputs/E077/explore/lmb0.0004/FMt_seed0;
#   4. phase 1's block (gsclab.analysis.fcgs_token).
# One job at a time beside the other queues (gsclab.gpuroom, 4 GB, checked twice 30 s apart; reserved in
# logs/gpu_reservations/e077.json; capped with GSCLAB_GPU_FRACTION). A job that stops without results is tried once
# more. Resumable (a job whose results.json exists is skipped).
#   scripts/train/tmux_run.sh e077 scripts/train/queue_E077.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e077.json
CONFIG=${ROOT}/configs/fcgs/e077.yaml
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
        --gpu-fraction "$(fraction "${NEED}")" --threads 4 --report-peak gsclab.fcgs_token_train "${CONFIG}" \
        "data.model_path=${out}" "$@" < /dev/null
}
job() {  # name, tag, overrides...: one logged job (gsclab.launch), tried twice; 0 when its results exist
    local name=$1 tag=$2; shift 2
    local out="outputs/E077/${name}"
    for attempt in 1 2; do
        [[ -f "${out}/results.json" ]] && break
        reserve "${NEED}"
        echo "[$(date -u +%FT%T)] E077 ${name} starts (reserved ${NEED} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.launch --exp E077 \
            --name "${name}" --module gsclab.fcgs_token_train --config "${CONFIG}" --output "${out}" --no-ledger \
            --tags "fcgs,part-token,${tag}" -- "$@" < /dev/null
        release
    done
    [[ -f "${out}/results.json" ]]
}

# ---------------------------------------------------------------- 1. the trial (not used for anything)
TRIAL=${ROOT}/outputs/E077/_trial
if [[ ! -f "${TRIAL}/checked" ]]; then
    reserve "${NEED}"
    echo "[$(date -u +%FT%T)] E077 trial starts"
    [[ -f "${TRIAL}/train/results.json" ]] || direct "${TRIAL}/train" arm=FDt lam=0.0004 seed=0 steps=300 \
        dev_every=300 dev_scenes=1 log_every=50 final_eval=false
    [[ -f "${TRIAL}/train/results.json" ]] || { echo "[$(date -u +%FT%T)] E077 trial: training failed: stopping"; release; exit 1; }
    [[ -f "${TRIAL}/posthoc/results.json" ]] || direct "${TRIAL}/posthoc" arm=FMpT lam=0.0004 seed=0 mode=evaluate \
        scene_set=dev limit=1 coded=false
    release
    .venv/bin/python - "${TRIAL}" <<'PY' || { echo "[$(date -u +%FT%T)] E077 trial: a check failed: stopping"; exit 1; }
import json
import sys
from pathlib import Path
trial = Path(sys.argv[1])
train = json.loads((trial / "train" / "results.json").read_text())["fcgs_token"]
curve = [json.loads(line) for line in (trial / "train" / "metrics.jsonl").read_text().splitlines() if line.strip()]
steps = [r for r in curve if "bits_per_gaussian" in r]
dev = [r for r in curve if "test_dev_bits" in r]
post = json.loads((trial / "posthoc" / "results.json").read_text())["fcgs_token"]["scenes"]
print("trial train:", train["arm"], train["training_parts"], train["extra_parameters"],
      f"{train['train_seconds']} s for 300 steps", "first/last bits per Gaussian",
      round(steps[0]["bits_per_gaussian"], 3), round(steps[-1]["bits_per_gaussian"], 3), "dev", dev[-1])
for sid, v in post.items():
    print("trial post-hoc:", sid[:12], {s: (round(v[s]["ideal"]), v[s]["token_bits"]) for s in ("fea", "feq", "geo")},
          "parts", len(v["tokens"]))
assert dev and dev[-1]["dev_token_bits"] == 3 * (32 * 8 + 16)
assert all(v[s]["token_bits"] == len(v["tokens"]) * (256 * 8 + 16) for v in post.values() for s in ("fea", "feq", "geo"))
PY
    date -u +%FT%T > "${TRIAL}/checked"
    echo "[$(date -u +%FT%T)] E077 trial passed (FDt: 300 steps at full size and a dev part; FMpT: a dev scene)"
fi

# ---------------------------------------------------------------- 2. the post-hoc arms (E069's checkpoints)
for seed in 0 1; do
    for arm in FMpT FDpT FDrpT; do
        name="explore/lmb0.0004/${arm}_seed${seed}"
        job "${name}" explore arm=${arm} lam=0.0004 seed=${seed} mode=evaluate scene_set=dev coded=false \
            || { echo "[$(date -u +%FT%T)] E077 ${name} failed twice: stopping"; exit 1; }
        echo "[$(date -u +%FT%T)] E077 ${name} done"
    done
done

# ---------------------------------------------------------------- 3. FMt (trained with tokens)
name="explore/lmb0.0004/FMt_seed0"
job "${name}" explore arm=FMt lam=0.0004 seed=0 \
    || { echo "[$(date -u +%FT%T)] E077 ${name} failed twice: stopping"; exit 1; }
echo "[$(date -u +%FT%T)] E077 ${name} done"

# ---------------------------------------------------------------- 4. phase 1's block
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_token
echo "[$(date -u +%FT%T)] E077 phase 1 done"
