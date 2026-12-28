#!/usr/bin/env bash
# E098's trial (docs/experiments/E098_fcgs_times.md): the four ways through the launcher as scripts/train/run_E098.sh starts them, on the first rows of two dev scenes, beside other jobs. The seconds
# mean nothing here; the ledgers, the round trips, the split and the tables are what is looked at. No scene of FCGS's test list is read.
#   e098_trial.sh [rows, default 60000]      (as a guest: ops/patient_run_ranked.sh)
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
ROOT=$(pwd); ROWS=${1:-60000}; OUT=outputs/E098/_trial/times_${ROWS}
SCENES=$(CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python -W ignore -c "
from gsclab.fcgs_combined_train import plys_of
from gsclab.fcgs_train import scene_id
s = [scene_id(p) for p in plys_of('dev')]
print('[' + ', '.join(repr(k) for k in s if k.startswith(('23a1c8101358', 'f49418591f84'))) + ']')" | tail -n 1)
echo "${SCENES}"
for way in fcgs fm still learning; do
    [[ -f "${OUT}/${way}/results.json" ]] && continue
    .venv/bin/python -m gsclab.launch --exp E098 --name "_trial/times_${ROWS}/${way}" --module gsclab.fcgs_times --config "${ROOT}/configs/fcgs/e098.yaml" --output "${OUT}/${way}" \
        --no-ledger --job-type time --tags "fcgs,memory,time,trial" -- "way=${way}" alone=false scene_set=dev "scenes=${SCENES}" "rows=${ROWS}" < /dev/null || { echo "[$(date -u +%FT%T)] E098 trial ${way} failed"; exit 1; }
    echo "[$(date -u +%FT%T)] E098 trial ${way} done"
done
CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python -c "
from pathlib import Path
from gsclab.analysis import fcgs_times as A
print(A.block(A.load(Path('${ROOT}/${OUT}'))))"
