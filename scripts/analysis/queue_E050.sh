#!/usr/bin/env bash
# E050: the frozen shared prior's mismatch on the trained attributes (docs/experiments/E050_prior_calibration.md).
# Nothing is trained. One probe at a time beside the training queues:
# - each probe is capped (gsclab.capped) and starts only when its need fits next to the queues' reservations and
#   the GPU's reported use (gsclab.gpuroom; e050 ranks first in configs/gpu_order.txt), reserving it in
#   logs/gpu_reservations/e050.json while it runs;
# - a run that fails is retried once with a larger cap (1.5 GB, then 2.5 GB).
# Order: PD, O3, P of seed 0, the same of seed 1, then the pretraining's scenes (PD6, P6).
# Resumable: runs with outputs/E050/<the run's path under outputs>/prior_calibration.json are skipped.
#   scripts/train/tmux_run.sh e050 scripts/analysis/queue_E050.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e050.json
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
trap 'rm -f "${RESERVATION}"' EXIT
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
mapfile -t RUNS < <(.venv/bin/python -c '
from gsclab.analysis import two_seeds
from gsclab.analysis.prior_calibration import PRETRAIN
from gsclab.paths import ROOT
runs = [r for seed in two_seeds.SEEDS for arm in ("PD", "O3", "P") for r in two_seeds.runs(arm, seed)]
runs += [scene for folder in PRETRAIN.values() for scene in sorted(folder.glob("*"))]
print("\n".join(str(r.relative_to(ROOT)) for r in runs))
')
echo "[$(date -u +%FT%T)] E050 queue: ${#RUNS[@]} runs"
for run in "${RUNS[@]}"; do
    out=outputs/E050/${run#outputs/}/prior_calibration.json
    for need in 1.5 2.5; do
        [[ -f "${out}" ]] && break
        until room "${need}" && sleep 30 && room "${need}"; do sleep 120; done
        mkdir -p "$(dirname "${RESERVATION}")"
        echo "{\"pid\": $$, \"gb\": ${need}}" > "${RESERVATION}"
        fraction=$(awk -v n="${need}" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }')
        echo "[$(date -u +%FT%T)] E050 probe ${run} (cap ${need} GB)"
        (cd third_party/COSA-GS && PYTHONPATH="$(pwd)/../../src:$(pwd)" nice -n 10 ../../.venv/bin/python -m gsclab.capped \
            --gpu-fraction "${fraction}" --threads 4 gsclab.probes.prior_calibration --runs "../../${run}") \
            || echo "[$(date -u +%FT%T)] E050 probe failed (cap ${need} GB): ${run}"
        rm -f "${RESERVATION}"
    done
    .venv/bin/python -m gsclab.analysis.prior_calibration > /dev/null
done
echo "[$(date -u +%FT%T)] E050 queue done"
