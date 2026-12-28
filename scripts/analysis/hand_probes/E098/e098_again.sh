#!/usr/bin/env bash
# E098 measured again, as its note says (docs/experiments/E098_fcgs_times.md): FCGS's own code once more with its reserve of the card's memory kept below the card's size, then the named ways, those
# during which the card was slow at a reading (below 80 % of the fastest). A way's first measurement is kept in outputs/E098/first. On a card that does nothing else (the module looks).
#   scripts/train/tmux_run.sh e098again scripts/analysis/hand_probes/E098/e098_again.sh [<way> ...]
set -uo pipefail
prlimit --pid $$ --core=1:1
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
ROOT=$(pwd)
if [[ ! -f outputs/E098/capped/fcgs/results.json ]]; then
    PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 GSCLAB_GPU_FRACTION=0.92 .venv/bin/python -m gsclab.launch --exp E098 --name capped/fcgs --module gsclab.fcgs_times \
        --config "${ROOT}/configs/fcgs/e098.yaml" --output outputs/E098/capped/fcgs --no-ledger --job-type time --tags "fcgs,memory,time" -- way=fcgs < /dev/null \
        || { echo "[$(date -u +%FT%T)] E098 capped/fcgs failed"; exit 1; }
    echo "[$(date -u +%FT%T)] E098 capped/fcgs done"
fi
mkdir -p outputs/E098/first
for way in "$@"; do
    if [[ -e "outputs/E098/first/${way}" ]]; then
        echo "[$(date -u +%FT%T)] E098 ${way}: its first measurement is put aside already"
    else
        mv "outputs/E098/times/${way}" "outputs/E098/first/${way}"
    fi
done
exec scripts/train/run_E098.sh
