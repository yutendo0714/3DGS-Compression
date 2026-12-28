#!/usr/bin/env bash
# A look for what may follow E097: the dev scene of E097's look trained once more without a single copy (gsclab.family_tree start=...: a Gaussian at every position of the look's model from the first
# step on, all alike, no cloning, splitting or pruning), and what the final head reads out of its decoded neighbours then. If near rows are alike because one was copied from the other, most of the
# gain of reading them goes; if they are alike because they show the same surface, it stays. A guest beside the queues (one run of 3DGS, and one of the measurement).
#   bash scripts/analysis/hand_probes/E097/e097_no_copies_look.sh            (through ops/patient_run_ranked.sh)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
ROOT=$(pwd)
SID=23a1c8101358792d8dd7685aca7d10269b704e9874989a2178890cdfcabbfe03
OUT=${ROOT}/outputs/E097/_trial/no_copies
MODEL=${OUT}/models/seed0/${SID}
[[ -f "${MODEL}/results.json" ]] || .venv/bin/python -m gsclab.launch --exp E097 --name _trial/no_copies/model --module gsclab.family_tree --config "${ROOT}/configs/fcgs/e097.yaml" \
    --output "${MODEL}" --no-ledger --tags "3dgs,family,trial" -- "scene=${SID}" "start=${ROOT}/outputs/E097/_trial/23a1c810/point_cloud/iteration_30000/point_cloud.ply" < /dev/null || exit 1
[[ -f "${OUT}/rows/results.json" ]] || .venv/bin/python -m gsclab.launch --exp E097 --name _trial/no_copies/rows --module gsclab.family_rows --config "${ROOT}/configs/fcgs/e097_rows.yaml" \
    --output "${OUT}/rows" --no-ledger --tags "fcgs,memory,family,trial" -- seed=0 "scenes=['${SID}']" "models=${OUT}/models" < /dev/null || exit 1
echo "[$(date -u +%FT%T)] the look without copies: done"
