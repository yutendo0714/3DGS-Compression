#!/usr/bin/env bash
# Hand probe 18: the refined variants of E092's head (gsclab.fcgs_refined_train) side by side with it, on E092's row files of seed 0 (memory R), measured on dev's drawn rows.
# A guest (CAP GB) that gives way to the queues (ops/patient_run_ranked.sh) and goes on later with the same bits.
#   scripts/analysis/hand_probes/E092/e092_refined.sh <run name> <steps> <arms, with commas> [key=value ...]
# SCENES: the number of training files (all: every one of the 480, once they are complete; a number: the first ones by name, for a trial).
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." || exit 1
name=$1; steps=$2; arms=$3; shift 3
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONPATH=src PYTHONWARNINGS=ignore PYTORCH_ALLOC_CONF=expandable_segments:True
ROWS=$(pwd)/outputs/E092/rows/R
SCENES=${SCENES:-all}
folder=${ROWS} N=480
if [[ ${SCENES} == all ]]; then
  [[ -f outputs/E092/rows/seed0.train.complete ]] || { echo "the training scenes' row files are not complete"; exit 1; }
else
  folder=$(pwd)/outputs/E092/_refined/rows_${SCENES} N=${SCENES}
  if [[ ! -d ${folder} ]]; then
    mkdir -p "${folder}/seed0/train"
    ls "${ROWS}/seed0/train" | grep "\.done$" | head -n "${SCENES}" | while read -r d; do
      for p in $(python3 -c "import json, sys; print(' '.join(json.load(open(sys.argv[1]))['files']))" "${ROWS}/seed0/train/${d}"); do ln -sf "${ROWS}/seed0/train/${p}" "${folder}/seed0/train/${p}"; done
    done
    ln -sfn "${ROWS}/seed0/dev" "${folder}/seed0/dev"
  fi
  N=$(ls "${folder}/seed0/train" | wc -l)
fi
echo "[$(date -u +%FT%T)] ${name}: ${N} training files, ${steps} steps, ${arms} $*"
CAP=${CAP:-2.4}
[[ -f outputs/E092/_refined/${name}/results.json ]] || GSCLAB_GPU_FRACTION=$(awk -v n="${CAP}" 'BEGIN { printf "%.4f", n / 24 }') \
  scripts/analysis/hand_probes/ops/patient_run_ranked.sh e092_refined "${CAP}" 24 \
  .venv/bin/python -m gsclab.launch --exp E092 --name "_refined/${name}" --module gsclab.fcgs_refined_train --config "$(pwd)/configs/fcgs/e092.yaml" \
  --output "$(pwd)/outputs/E092/_refined/${name}" --no-ledger --tags "fcgs,memory,trial" -- mode=train memory=R seed=0 "arms=${arms}" "rows_dir=${folder}" \
  "train_scenes=${N}" "steps=${steps}" pass_rows=256 curve_every=1200 save_every=250 give_way=e092_refined "$@"
rc=$?
echo "[$(date -u +%FT%T)] ${name}: rc=${rc}"
exit "${rc}"
