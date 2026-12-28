#!/usr/bin/env bash
# The learning arm's real file once more, with the codec as it is since 2026-12-28 01:18 (a learning head is no longer shown the marks of an earlier file): the queue's own check
# (scripts/train/queue_E093.sh, step 2: the first 200,000 Gaussians of dev's first scene, one process writes, another reads), and the measurement's bits of the same rows beside the file's.
#   e093_codec_after_fix.sh [folder]      (as a guest: ops/patient_run_ranked.sh)
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
ROOT=$(pwd); FOLDER=${1:-outputs/E093/codec_fixed}; CKPT=${ROOT}/outputs/E093/head/seed0/checkpoint.pt
export PYTHONPATH=src
LEARNING=$(.venv/bin/python -c "import yaml; print(yaml.safe_load(open('configs/fcgs/e098.yaml'))['arms']['learning'])")
PLY=$(CUDA_VISIBLE_DEVICES= .venv/bin/python -W ignore -c "from gsclab.fcgs_combined_train import plys_of; print(plys_of('dev')[0])" | tail -n 1)
echo "${LEARNING} ${PLY}"
mkdir -p "${FOLDER}"
if [[ ! -f ${FOLDER}/checked ]]; then
    .venv/bin/python -W ignore -m gsclab.fcgs_quick_codec encode "${PLY}" "${FOLDER}/scene.bin" --arm "${LEARNING}" --checkpoint "${CKPT}" --rows 200000 --parts 1 \
        && .venv/bin/python -W ignore -m gsclab.fcgs_quick_codec decode "${FOLDER}/scene.bin" "${FOLDER}/decoded.pt" --checkpoint "${CKPT}" || exit 1
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.fcgs_codec check "${FOLDER}/scene.bin" "${FOLDER}/decoded.pt" || exit 2
    touch "${FOLDER}/checked"
fi
[[ -f ${FOLDER}/measure/results.json ]] || .venv/bin/python -W ignore scripts/analysis/hand_probes/E093/e093_measure_cut.py 200000 "${ROOT}/${FOLDER}/measure"
