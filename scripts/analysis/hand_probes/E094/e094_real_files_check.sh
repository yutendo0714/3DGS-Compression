#!/usr/bin/env bash
# E094's check on ten held-out scenes of E093 (docs/experiments/E094_fcgs_combined_rates.md, the addendum on real files): FM, the head still and the head learning, seed 0, lambda 4e-4, written by the
# rapid codec and read back by another process; then the savings beside those of the registered measurement (e094_real_files_check.py). Finished scenes are kept.
# As a guest beside the queues:
#   scripts/analysis/hand_probes/ops/patient_run_ranked.sh e094_check <GB> <hours> scripts/analysis/hand_probes/E094/e094_real_files_check.sh
# (GSCLAB_GPU_FRACTION = GB / 24 - 0.004 in the environment.) The list: the 1st, 9th, 17th, ... of heldout100f, ten of them, which E093's seed 0 has measured already.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
ROOT=$(pwd)
OUT=outputs/E094/rapid_check
HEAD="E092:R.VPADKGL.att+AT"
LEARNS="${HEAD}@head=1e-3+fm=1e-4+const=10+decay=300+ramp=64+mean=1+white=1+thin=262144+geo:thin=524288"          # (E093's `learning`)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
run() {  # folder, arm, checkpoint, mode
    [[ -f "${OUT}/$1/$4/results.json" ]] && return 0
    echo "[$(date -u +%FT%T)] $1 $4"
    .venv/bin/python -m gsclab.launch --exp E094 --name "rapid_check/$1/$4" --module gsclab.fcgs_rate_files --config "${ROOT}/configs/fcgs/e094_files.yaml" --output "${OUT}/$1/$4" --no-ledger \
        --tags "fcgs,memory,final-head,rates,files,check" -- "mode=$4" codec=rapid "arm=$2" lam=0.0004 scene_set=heldout100f/8 limit=10 "checkpoint=${ROOT}/$3" \
        "files=${ROOT}/${OUT}/$1/bin" "written=${ROOT}/${OUT}/$1/encode/results.json" < /dev/null || { echo "[$(date -u +%FT%T)] $1 $4 failed"; return 1; }
}
for mode in encode decode; do
    run FM FM outputs/E069/lmb0.0004/FM_seed0_80k/checkpoint.pt "${mode}" || exit 1
    run still "${HEAD}" outputs/E093/head/seed0/checkpoint.pt "${mode}" || exit 1
    run learning "${LEARNS}" outputs/E093/head/seed0/checkpoint.pt "${mode}" || exit 1
done
CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/analysis/hand_probes/E094/e094_real_files_check.py "${OUT}"
