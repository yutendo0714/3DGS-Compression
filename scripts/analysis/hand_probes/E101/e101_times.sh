#!/usr/bin/env bash
# E101 (docs/experiments/E101_fcgs_rapid.md): the smallest scene written by one process and read by another, then the three scenes on E098's clock, then the note's table. On a card that does nothing
# else (the timing looks: it ends if another process has the card open).
#   scripts/train/tmux_run.sh e101 scripts/analysis/hand_probes/E101/e101_times.sh
set -uo pipefail
prlimit --pid $$ --core=1:1
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
ROOT=$(pwd)
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
ARM="E092:R.VPADKGL.att+AT"; WEIGHTS="${ROOT}/outputs/E093/head/seed0/checkpoint.pt"; APART=outputs/E101/apart
if [[ ! -f "${APART}/read.pt.json" ]]; then
    PLY=$(ls /datasets/DL3DV-GS-960P/3DGS/*/4c3b30427d79a95d0f1c5b5e56e9028727da5b8e32013a250afe843c5c09caa5/point_cloud/iteration_30000/point_cloud.ply)
    PYTHONPATH=src .venv/bin/python -m gsclab.fcgs_rapid encode "${PLY}" "${APART}/scene.bin" --arm "${ARM}" --checkpoint "${WEIGHTS}" < /dev/null || { echo "writing failed"; exit 1; }
    PYTHONPATH=src .venv/bin/python -m gsclab.fcgs_rapid decode "${APART}/scene.bin" "${APART}/read.pt" --checkpoint "${WEIGHTS}" < /dev/null || { echo "reading failed"; exit 1; }
fi
for way in rapid rapid_learning; do
    [[ -f "outputs/E101/times/${way}/results.json" ]] && continue
    .venv/bin/python -m gsclab.launch --exp E101 --name "times/${way}" --module gsclab.fcgs_rapid_times --config "${ROOT}/configs/fcgs/e101.yaml" --output "outputs/E101/times/${way}" \
        --no-ledger --job-type time --tags "fcgs,memory,time" -- "way=${way}" < /dev/null || { echo "[$(date -u +%FT%T)] E101 ${way} failed"; exit 1; }
    echo "[$(date -u +%FT%T)] E101 ${way} done"
done
CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python -m gsclab.analysis.fcgs_rapid_times
echo "[$(date -u +%FT%T)] E101 done"
