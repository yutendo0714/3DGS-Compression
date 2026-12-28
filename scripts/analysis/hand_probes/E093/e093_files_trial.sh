#!/usr/bin/env bash
# Before the queues of E093's, E094's and E095's real files start (docs/experiments/E093_fcgs_learning_head.md, the addendum of 2026-12-28 on real files): the untaught head behind the rapid codec for the
# first time, and what the heaviest files need of the card. One step a call:
#   same       `learning` on the smallest scene of E094's check, after the learner's module was given the untaught head's replay: the file must be the very same
#   small      the untaught head (`fresh`) on heldout100f's first scene (0.65 M Gaussians, measured in counted bits): written by one process, read by another, its size beside the counted one
#   large      `fresh` at 4e-4 on dev's largest scene (4.48 M): written only
#   low        `learning` at 1e-4 on the same scene, with E094's trial head (that rate has the widest tables): written only
#   bare       FM alone at 1e-4 on the same scene: written only
# As a guest beside the queues, GSCLAB_GPU_FRACTION in the environment:
#   scripts/analysis/hand_probes/ops/patient_run_ranked.sh e093_guest <GB> <hours> scripts/analysis/hand_probes/E093/e093_files_trial.sh <step>
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
ROOT=$(pwd)
OUT=outputs/E093/_files_trial
HEAD="E092:R.VPADKGL.att+AT"
FRESH="${HEAD}@head=1e-3+fm=1e-4+fresh=1+mean=1+replay=3+geo:head=3e-3"                                          # (E093's `fresh`)
LEARNS="${HEAD}@head=1e-3+fm=1e-4+const=10+decay=300+ramp=64+mean=1+white=1+thin=262144+geo:thin=524288"          # (E093's `learning`)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
run() {  # folder, arm, checkpoint, mode, lambda, overrides naming the scenes...
    local folder=$1 arm=$2 checkpoint=$3 mode=$4 lam=$5; shift 5
    [[ -f "${OUT}/${folder}/${mode}/results.json" ]] && return 0
    mkdir -p "${OUT}/${folder}/${mode}"
    echo "[$(date -u +%FT%T)] ${folder} ${mode}"
    .venv/bin/python -m gsclab.fcgs_rate_files "${ROOT}/configs/fcgs/e094_files.yaml" "data.model_path=${ROOT}/${OUT}/${folder}/${mode}" "mode=${mode}" codec=rapid "arm=${arm}" "lam=${lam}" \
        "checkpoint=${ROOT}/${checkpoint}" "files=${ROOT}/${OUT}/${folder}/bin" "written=${ROOT}/${OUT}/${folder}/encode/results.json" "$@" < /dev/null || { echo "[$(date -u +%FT%T)] ${folder} ${mode} failed"; return 1; }
}
case ${1:?same, small, large, low or bare} in
    same)
        run learning "${LEARNS}" outputs/E093/head/seed0/checkpoint.pt encode 0.0004 scene_set=heldout100f scene=859e25a4e4b4 || exit 1
        .venv/bin/python -c "
import json, sys
a, b = (json.load(open(p))['fcgs']['scenes'] for p in sys.argv[1:])
same = {sid[:12]: (r['bytes'], b[sid]['bytes'], r['sha256'] == b[sid]['sha256']) for sid, r in a.items()}
print('the same file as before the change:', same)
sys.exit(not all(v[-1] for v in same.values()))" "${OUT}/learning/encode/results.json" outputs/E094/rapid_check/learning/encode/results.json || exit 1 ;;
    small)
        for mode in encode decode; do run fresh "${FRESH}" outputs/E093/head/seed0/checkpoint.pt "${mode}" 0.0004 scene_set=heldout100f limit=1 || exit 1; done
        CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/analysis/hand_probes/E093/e093_files_beside_counted.py "${OUT}/fresh/encode/results.json" ;;
    large) run fresh_large "${FRESH}" outputs/E093/head/seed0/checkpoint.pt encode 0.0004 scene_set=dev scene=b19269cae43c || exit 1 ;;
    low) run learning_low "${LEARNS}" outputs/E094/_small/lmb0.0001/head/checkpoint.pt encode 0.0001 scene_set=dev scene=b19269cae43c || exit 1 ;;
    bare) run fm_low FM outputs/E069/lmb0.0001/FM_seed0_80k/checkpoint.pt encode 0.0001 scene_set=dev scene=b19269cae43c || exit 1 ;;
    *) echo "same, small, large, low or bare, not $1"; exit 2 ;;
esac
echo "[$(date -u +%FT%T)] $1 done"
