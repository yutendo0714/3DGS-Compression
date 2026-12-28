#!/usr/bin/env bash
# The final head's codec with two of its loops as single kernels (gsclab.fcgs_fast_codec: the same files and symbols as gsclab.fcgs_quick_codec's), timed as scripts/train/run_E098.sh times its ways, on
# E098's smallest scene: a description beside the registered table (the note's entry of 2026-12-28). On a card that does nothing else.
set -uo pipefail
prlimit --pid $$ --core=1:1
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
ROOT=$(pwd)
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
SMALLEST="scenes=['4c3b30427d79a95d0f1c5b5e56e9028727da5b8e32013a250afe843c5c09caa5']"
for way in still learning; do
    [[ -f "outputs/E098/times_fast/${way}/results.json" ]] && continue
    .venv/bin/python -m gsclab.launch --exp E098 --name "times_fast/${way}" --module gsclab.fcgs_fast_codec --config "${ROOT}/configs/fcgs/e098.yaml" --output "outputs/E098/times_fast/${way}" \
        --no-ledger --job-type time --tags "fcgs,memory,time,fused" -- "way=${way}" "${SMALLEST}" < /dev/null || { echo "[$(date -u +%FT%T)] ${way} failed"; exit 1; }
done
