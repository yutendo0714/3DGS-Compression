#!/usr/bin/env bash
# E092's training length, width, batch and number of scenes: one arm by the real trainer (gsclab.fcgs_combined_train) on the row files
# of seed 0 that E091's queue left (memory M), measured on dev's 20 scenes. A guest of 1.6 GB (CAP) that gives way to the queues
# (ops/patient_run_ranked.sh) and goes on later with the same bits. (A run that goes on after a stop needs 2.1: the measurement's first pass then
# comes after the training's graphs were captured, not before.)
#   scripts/analysis/hand_probes/E092/e092_length.sh <run name> <steps> <scenes: all or a number> [key=value ...]
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." || exit 1
name=$1; steps=$2; scenes=$3; shift 3
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONPATH=src PYTHONWARNINGS=ignore PYTORCH_ALLOC_CONF=expandable_segments:True
ROWS=$(pwd)/outputs/E091/rows/seed0
OUT=$(pwd)/outputs/E092/_length
if [[ ! -f ${OUT}/files ]]; then                               # the complete files, linked: their number is fixed from here on
  mkdir -p "${OUT}/rows_all/seed0/train"
  for f in "${ROWS}"/train/*.done; do
    for p in $(python3 -c "import json, sys; print(' '.join(json.load(open(sys.argv[1]))['files']))" "$f"); do
      ln -sf "${ROWS}/train/$p" "${OUT}/rows_all/seed0/train/$p"
    done
  done
  ln -sfn "${ROWS}/dev" "${OUT}/rows_all/seed0/dev"
  ls "${OUT}/rows_all/seed0/train" | wc -l > "${OUT}/files"
fi
folder=${OUT}/rows_${scenes}
if [[ ${scenes} != all && ! -d ${folder} ]]; then              # the first ones by name (the names are hashes)
  mkdir -p "${folder}/seed0/train"
  ls "${OUT}/rows_all/seed0/train" | head -n "${scenes}" | while read -r p; do ln -sf "${ROWS}/train/$p" "${folder}/seed0/train/$p"; done
  ln -sfn "${ROWS}/dev" "${folder}/seed0/dev"
fi
N=$(ls "${folder}/seed0/train" | wc -l)
echo "[$(date -u +%FT%T)] ${name}: ${N} training files, ${steps} steps $*"
CAP=${CAP:-1.6}
[[ -f outputs/E092/_length/${name}/results.json ]] || GSCLAB_GPU_FRACTION=$(awk -v n="${CAP}" 'BEGIN { printf "%.4f", n / 24 }') \
  scripts/analysis/hand_probes/ops/patient_run_ranked.sh e092_length "${CAP}" 24 \
  .venv/bin/python -m gsclab.launch --exp E092 --name "_length/${name}" --module gsclab.fcgs_combined_train --config "$(pwd)/configs/fcgs/e091.yaml" \
  --output "outputs/E092/_length/${name}" --no-ledger --tags "fcgs,memory,trial" -- mode=train memory=M seed=0 arms=EPAD.att "rows_dir=${folder}" \
  "train_scenes=${N}" "steps=${steps}" "blocks={fea: 1, feq: 1, geo: 1}" file_rows=8192 batch=2048 pass_rows=512 graphs=true curve_every=$((steps / 4)) \
  curve_scenes=5 log_every=100 save_every=250 give_way=e092_length "$@"
rc=$?
echo "[$(date -u +%FT%T)] ${name}: rc=${rc}"
exit "${rc}"
