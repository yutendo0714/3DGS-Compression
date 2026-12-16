#!/usr/bin/env bash
# E084 (docs/experiments/E084_fcgs_memory_form.md), phase 1 (dev, lambda 4e-4, seeds 0 and 1; not judged): a learnt
# attention over the 64 nearest earlier-stage rows in 3D inside FCGS's mixture, on E069's FM (frozen)
# (gsclab.fcgs_memory_train, configs/fcgs/e084.yaml):
#   1. the trial (outputs/E084/_trial, unlogged, used for nothing else): MC and M for 300 steps at the full batch and
#      full parts with a dev part measured at the end; the decode check of the trial's M on dev's first part; R and
#      L for 50 steps each;
#   2. M, seed 0, for 20,000 and 40,000 steps (the budget check; gsclab.analysis.fcgs_memory_form --budget gives the
#      steps of every other run);
#   3. MC, R, L for seed 0 and M, MC, R, L for seed 1 at those steps;
#   4. phase 1's block (gsclab.analysis.fcgs_memory_form).
# One job at a time beside the other queues (gsclab.gpuroom, 4 GB, checked twice 30 s apart; reserved in
# logs/gpu_reservations/e084.json; capped with GSCLAB_GPU_FRACTION). A job that stops without results is tried once
# more. Resumable (a job whose results.json exists is skipped).
# 2026-12-16 07:09: M seed 0's final evaluation (every dev part) ran out of the 4 GB after its 20,000 steps; the
# second try would have trained it again. Since then the module evaluates one stream at a time on the GPU, and a
# job whose checkpoint.pt exists (its training ended) only evaluates (gsclab.fcgs_memory_train.finished): its
# second try is the evaluation alone. The final evaluation at full size was checked by hand before the restart
# (M seed 0's checkpoint and the trial's MC, on dev's heaviest scene: the note's entry of 12-16).
#   scripts/train/tmux_run.sh e084 scripts/train/queue_E084.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e084.json
CONFIG=${ROOT}/configs/fcgs/e084.yaml
NEED=4
# 2026-12-16: a job whose training ended (its checkpoint.pt exists) only evaluates (gsclab.fcgs_memory_train.finished);
# the evaluation peaked at 3.07 GiB on dev's heaviest part (the note's entry of 12-16 07:53), so it reserves 3.5 GB
NEED_EVAL=3.5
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
        --gpu-fraction "$(fraction "${NEED}")" --threads 4 --report-peak gsclab.fcgs_memory_train "${CONFIG}" \
        "data.model_path=${out}" "$@" < /dev/null
}
job() {  # name, overrides...: one logged job (gsclab.launch), tried twice; 0 when its results exist
    local name=$1; shift
    local out="outputs/E084/${name}"
    local need
    for attempt in 1 2; do
        [[ -f "${out}/results.json" ]] && break
        need=${NEED}
        [[ -f "${out}/checkpoint.pt" ]] && need=${NEED_EVAL}
        reserve "${need}"
        echo "[$(date -u +%FT%T)] E084 ${name} starts (reserved ${need} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${need}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.launch --exp E084 \
            --name "${name}" --module gsclab.fcgs_memory_train --config "${CONFIG}" --output "${out}" --no-ledger \
            --tags "fcgs,memory,phase1" -- "$@" < /dev/null
        release
    done
    [[ -f "${out}/results.json" ]]
}

# ---------------------------------------------------------------- 1. the trial (not used for anything)
TRIAL=${ROOT}/outputs/E084/_trial
if [[ ! -f "${TRIAL}/checked" ]]; then
    reserve "${NEED}"
    echo "[$(date -u +%FT%T)] E084 trial starts"
    for arm in MC M; do
        [[ -f "${TRIAL}/${arm}/results.json" ]] || direct "${TRIAL}/${arm}" arm=${arm} seed=0 steps=300 \
            dev_every=300 dev_scenes=1 log_every=50 final_eval=false
        [[ -f "${TRIAL}/${arm}/results.json" ]] || { echo "[$(date -u +%FT%T)] E084 trial: ${arm} failed: stopping"; release; exit 1; }
    done
    # the note's "small part": the first 200,000 Gaussians of dev's first part (a whole part's check needs ~6 GB:
    # E069's took 5.26 GiB; phase 2's checks reserve 8 GB)
    [[ -f "${TRIAL}/decode_M/results.json" ]] || direct "${TRIAL}/decode_M" arm=M seed=0 mode=decode_check \
        dev_scenes=1 decode_rows=200000 "checkpoint=${TRIAL}/M/checkpoint.pt"
    for arm in R L; do
        [[ -f "${TRIAL}/${arm}/results.json" ]] || direct "${TRIAL}/${arm}" arm=${arm} seed=0 steps=50 \
            dev_every=50 dev_scenes=1 log_every=25 final_eval=false
        [[ -f "${TRIAL}/${arm}/results.json" ]] || { echo "[$(date -u +%FT%T)] E084 trial: ${arm} failed: stopping"; release; exit 1; }
    done
    release
    .venv/bin/python - "${TRIAL}" <<'PY' || { echo "[$(date -u +%FT%T)] E084 trial: a check failed: stopping"; exit 1; }
import json
import sys
from pathlib import Path
trial = Path(sys.argv[1])
for arm in ("MC", "M", "R", "L"):
    info = json.loads((trial / arm / "results.json").read_text())["fcgs"]
    curve = [json.loads(line) for line in (trial / arm / "metrics.jsonl").read_text().splitlines() if line.strip()]
    steps = [r for r in curve if "bits_per_gaussian" in r]
    dev = [r for r in curve if "test_dev_bits" in r]
    print(f"trial {arm}: {info['train_seconds']} s,", info["head_parameters"], "bits per Gaussian",
          round(steps[0]["bits_per_gaussian"], 3), "->", round(steps[-1]["bits_per_gaussian"], 3),
          "(FM", round(steps[-1]["fm_bits_per_gaussian"], 3), ") dev", dev[-1])
    assert dev and dev[-1]["test_dev_bits"] > 0
check = json.loads((trial / "decode_M" / "results.json").read_text())["fcgs"]
print("trial decode check:", check["all_equal"], {sid: {s: (v[s]["symbols_equal"], v[s]["memory_equal"], v[s]["bytes"])
                                                       for s in ("fea", "feq", "geo")} for sid, v in check["dev"].items()})
assert check["all_equal"]
PY
    date -u +%FT%T > "${TRIAL}/checked"
    echo "[$(date -u +%FT%T)] E084 trial passed (MC and M: 300 steps at full size and a dev part; the decode check; R and L)"
fi

# ---------------------------------------------------------------- 2. the budget check (M, seed 0)
for steps in 20000 40000; do
    name="phase1/lmb0.0004/M_seed0$([[ ${steps} -eq 40000 ]] && echo _40k)"
    job "${name}" arm=M seed=0 steps=${steps} || { echo "[$(date -u +%FT%T)] E084 ${name} failed twice: stopping"; exit 1; }
    echo "[$(date -u +%FT%T)] E084 ${name} done"
done
STEPS=$(CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_memory_form --budget) \
    || { echo "[$(date -u +%FT%T)] E084 budget check could not be read: stopping"; exit 1; }
SUFFIX=$([[ ${STEPS} -eq 40000 ]] && echo _40k)
echo "[$(date -u +%FT%T)] E084 budget check: ${STEPS} steps"

# ---------------------------------------------------------------- 3. the other arms
for seed in 0 1; do
    for arm in M MC R L; do
        [[ ${arm} == M && ${seed} -eq 0 ]] && continue
        name="phase1/lmb0.0004/${arm}_seed${seed}${SUFFIX}"
        job "${name}" arm=${arm} seed=${seed} steps=${STEPS} \
            || { echo "[$(date -u +%FT%T)] E084 ${name} failed twice: stopping"; exit 1; }
        echo "[$(date -u +%FT%T)] E084 ${name} done"
    done
done

# ---------------------------------------------------------------- 4. phase 1's block
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_memory_form
echo "[$(date -u +%FT%T)] E084 phase 1 done"
