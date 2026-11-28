#!/usr/bin/env bash
# E050's trial, not used for any verdict: the calibration probe (gsclab.probes.prior_calibration) on one PD run (E041,
# counter lambda 0.002, seed 0), to check that the loader takes the shared-prior model, that B0 reproduces the
# ledger, and how long a run takes. Writes outputs/E050/_trial/pd_counter_lmb0.002_seed0.json.
# In tmux, so that it outlives the session that starts it (2026-11-28: a trial started as a background task of
# the working session died with that session at 2026-11-27 22:1x):
#   scripts/train/tmux_run.sh e050t scripts/analysis/trial_E050.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e050_trial.json
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
trap 'rm -f "${RESERVATION}"' EXIT
NEED=${NEED:-1.5}
RUN=outputs/E041/mipnerf360/counter/shared_prior_lmb0.002_ol_d128_pd6_seed0
OUT=outputs/E050/_trial/pd_counter_lmb0.002_seed0.json
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
until room "${NEED}" && sleep 30 && room "${NEED}"; do sleep 120; done
mkdir -p "$(dirname "${RESERVATION}")" "$(dirname "${OUT}")"
echo "{\"pid\": $$, \"gb\": ${NEED}}" > "${RESERVATION}"
fraction=$(awk -v n="${NEED}" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }')
echo "[$(date -u +%FT%T)] E050 trial ${RUN} (cap ${NEED} GB)"
(cd third_party/COSA-GS && PYTHONPATH="$(pwd)/../../src:$(pwd)" nice -n 10 ../../.venv/bin/python -m gsclab.capped \
    --gpu-fraction "${fraction}" --threads 4 gsclab.probes.prior_calibration --runs "../../${RUN}" --out "../../${OUT}")
status=$?
echo "[$(date -u +%FT%T)] E050 trial exit=${status}"
exit ${status}
