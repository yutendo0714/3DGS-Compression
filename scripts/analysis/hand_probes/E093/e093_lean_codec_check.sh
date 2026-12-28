#!/usr/bin/env bash
# Two versions of the quick codec against each other: the same files byte by byte, read back by the new one, and the card's memory. Used on 2026-12-28 for the path without FM's errors at the decoded
# rows, which the heads that read the candidates' symbols only (V) do not look at (docs/experiments/E093_fcgs_learning_head.md, 12-28).
#   e093_lean_codec_check.sh <root of the package before> <root of the package after> <folder>      (each root holds src/gsclab; as a guest: ops/patient_run_ranked.sh)
OLD=$(realpath "$1"); NEW=$(realpath "$2"); mkdir -p "$3"; OUT=$(realpath "$3")
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
CKPT=$(pwd)/outputs/E093/head/seed0/checkpoint.pt; STILL="E092:R.VPADKGL.att+AT"
LEARNING=$(.venv/bin/python -c "import yaml; print(yaml.safe_load(open('configs/fcgs/e098.yaml'))['arms']['learning'])")
PLY=$(ls -d /datasets/DL3DV-GS-960P/3DGS/*/f49418591f84*)/point_cloud/iteration_30000/point_cloud.ply
code() { PYTHONPATH=$1/src .venv/bin/python -W ignore -m gsclab.fcgs_quick_codec "${@:2}"; }
both() {  # name, arm, the rest of encode's arguments: written by both versions, the same bytes
    [[ -f ${OUT}/$1_old.bin ]] || code "${OLD}" encode "${PLY}" "${OUT}/$1_old.bin" --arm "$2" --checkpoint "${CKPT}" "${@:3}" || exit 1
    [[ -f ${OUT}/$1_new.bin ]] || code "${NEW}" encode "${PLY}" "${OUT}/$1_new.bin" --arm "$2" --checkpoint "${CKPT}" "${@:3}" || exit 1
    cmp "${OUT}/$1_old.bin" "${OUT}/$1_new.bin" && echo "$1: the same $(stat -c %s "${OUT}/$1_new.bin") bytes" || exit 2
}
read_back() {  # name
    [[ -f ${OUT}/$1.pt ]] || code "${NEW}" decode "${OUT}/$1_new.bin" "${OUT}/$1.pt" --checkpoint "${CKPT}" || exit 1
    CUDA_VISIBLE_DEVICES= PYTHONPATH=${NEW}/src .venv/bin/python -m gsclab.fcgs_codec check "${OUT}/$1_new.bin" "${OUT}/$1.pt" || exit 2
}
both parts "${STILL}" --rows 30000 --parts 2; read_back parts          # (the rows of an earlier part are candidates too)
both learning "${LEARNING}" --rows 200000 --parts 1; read_back learning
both still "${STILL}" --rows 200000 --parts 1
echo "all the same"
