#!/usr/bin/env bash
# E086's trial by hand (the note's 実行: the queue's trial step, the same commands and checks, in the 3.5 GB hand-probe
# room; reserved in logs/gpu_reservations/e086_trial.json). Writes outputs/E086/_trial/checked when both checks hold.
set -uo pipefail
cd /workspace/3DGS-Compression
ROOT=$(pwd)
RESERVATION=logs/gpu_reservations/e086_trial.json
CONFIG=${ROOT}/configs/fcgs/e086.yaml
NEED=3.5
E084=${ROOT}/outputs/E084/phase1/lmb0.0004
TRIAL=${ROOT}/outputs/E086/_trial
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
trap 'rm -f "${RESERVATION}"' EXIT
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
direct() {
    local out=$1; shift
    mkdir -p "${out}"
    GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_MODE=disabled \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.capped \
        --gpu-fraction "$(fraction "${NEED}")" --threads 4 --report-peak gsclab.fcgs_posterior "${CONFIG}" \
        "data.model_path=${out}" "$@" < /dev/null
}
until .venv/bin/python -m gsclab.gpuroom --jobs scripts/train/E032.jobs.jsonl --need "${NEED}" > /dev/null; do sleep 60; done
mkdir -p "$(dirname "${RESERVATION}")"
echo "{\"pid\": $$, \"gb\": ${NEED}}" > "${RESERVATION}"
echo "[$(date -u +%FT%T)] E086 trial (by hand) starts"
[[ -f "${TRIAL}/decode/results.json" ]] || direct "${TRIAL}/decode" mode=decode_check seed=0 dev_scenes=1 \
    decode_rows=200000 "checkpoint=${E084}/M_seed0/checkpoint.pt"
echo "[$(date -u +%FT%T)] decode check exit $?"
[[ -f "${TRIAL}/eval/results.json" ]] || direct "${TRIAL}/eval" mode=evaluate seed=0 scene_set=dev limit=1 \
    coded=true "checkpoint=${E084}/M_seed0/checkpoint.pt"
echo "[$(date -u +%FT%T)] evaluation exit $?"
rm -f "${RESERVATION}"
.venv/bin/python -c "import json, sys; sys.exit(0 if json.load(open('${TRIAL}/decode/results.json'))['fcgs']['all_equal'] else 1)" \
    || { echo "[$(date -u +%FT%T)] E086 trial: the small decode check is not exact"; exit 1; }
.venv/bin/python - "${TRIAL}/eval/results.json" "${E084}/M_seed0/results.json" <<'PY' || { echo "[$(date -u +%FT%T)] E086 trial: a check failed"; exit 1; }
import json
import sys
mine = json.load(open(sys.argv[1]))["fcgs"]["scenes"]
ref = json.load(open(sys.argv[2]))["fcgs"]["dev"]
(sid, v), = mine.items()
worst = 0.0
for s in ("fea", "feq", "geo"):
    for k, rk in (("m", "ideal"), ("fm", "fm")):
        worst = max(worst, abs(v[s][k] - ref[sid][s][rk]) / ref[sid][s][rk])
    print(f"trial {sid[:12]} {s}: P {v[s]['ideal']:.0f} M {v[s]['m']:.0f} FM {v[s]['fm']:.0f} "
          f"coded P {v[s]['coded']:.0f} M {v[s]['coded_m']:.0f}")
print("trial: largest relative difference of M and FM from E084's evaluation", worst)
assert worst < 1e-6
PY
date -u +%FT%T > "${TRIAL}/checked"
echo "[$(date -u +%FT%T)] E086 trial passed (the small decode check exact; M and FM equal E084's evaluation)"
