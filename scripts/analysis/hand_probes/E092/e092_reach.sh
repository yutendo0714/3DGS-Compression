#!/usr/bin/env bash
# E091's hand probes 12, 14 and 15 by the real trainer (gsclab.fcgs_combined_train): the head over one memory (R: everything decoded before,
# near in the scene; Rn: the same near in FCGS's frame; M: E084's candidates) on the row files of the same 53 training parts and the same
# drawn rows, 600 steps of 2,048 rows as the probes before. The readings are those fixed on 12-26 (06:08, 08:26 and 08:55, E091's note):
# e091_reach_summary.py and e092_length_summary.py. A guest of 2 GB that gives way to the queues.
#   scripts/analysis/hand_probes/E092/e092_reach.sh <memory> <arms> [<folder of the row files> [<run name>]]
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." || exit 1
memory=$1; arms=$2; from=${3:-outputs/E092/_rows_probe14}; name=${4:-$1}
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONPATH=src PYTHONWARNINGS=ignore PYTORCH_ALLOC_CONF=expandable_segments:True
ROWS=$(pwd)/${from}/${memory}/seed0
OUT=$(pwd)/outputs/E092/_probe14
LINKS=${OUT}/rows_${name}
if [[ ! -d ${LINKS} ]]; then                                   # the 53 training files of probe 14, by name
  mkdir -p "${LINKS}/seed0/train"
  for f in "$(pwd)"/outputs/E092/_rows_probe14/R/seed0/train/*.pt; do
    p=${ROWS}/train/$(basename "${f}")
    [[ -f ${p} ]] || { echo "${p} is missing"; rm -r "${LINKS}"; exit 1; }
    ln -s "${p}" "${LINKS}/seed0/train/$(basename "${f}")"
  done
  ln -s "${ROWS}/dev" "${LINKS}/seed0/dev"
fi
N=$(ls "${LINKS}/seed0/train" | wc -l)
echo "[$(date -u +%FT%T)] ${name}: ${N} training files, ${arms}"
[[ -f ${OUT}/${name}/results.json ]] || GSCLAB_GPU_FRACTION=0.075 scripts/analysis/hand_probes/ops/patient_run.sh e092_reach 2.0 24 \
  .venv/bin/python -m gsclab.launch --exp E092 --name "_probe14/${name}" --module gsclab.fcgs_combined_train --config "$(pwd)/configs/fcgs/e092.yaml" \
  --output "outputs/E092/_probe14/${name}" --no-ledger --tags "fcgs,memory,trial" -- mode=train "memory=${memory}" seed=0 "arms=${arms}" \
  "rows_dir=${LINKS}" "train_scenes=${N}" steps=600 batch=2048 pass_rows=512 hidden=128 graphs=true curve_every=200 curve_scenes=5 log_every=100 save_every=200 \
  give_way=e092_reach
rc=$?
echo "[$(date -u +%FT%T)] ${name}: rc=${rc}"
exit "${rc}"
