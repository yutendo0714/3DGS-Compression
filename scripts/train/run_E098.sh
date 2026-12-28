#!/usr/bin/env bash
# E098 (docs/experiments/E098_fcgs_times.md): the seconds and the memory of writing and reading three scenes, by FCGS, by FM and by the final head, on a card that does nothing else.
# Not a queue: every other job has to be stopped by hand before it (the module looks: it ends if another process has the card open), and started again after it (scripts/train/restart_queues.sh).
#   scripts/train/tmux_run.sh e098 scripts/train/run_E098.sh
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
SMALLEST="scenes=['4c3b30427d79a95d0f1c5b5e56e9028727da5b8e32013a250afe843c5c09caa5']"
for way in fcgs fm still learning full no_regression no_attention; do
    [[ -f "outputs/E098/times/${way}/results.json" ]] && continue
    few=(); case "${way}" in full|no_regression|no_attention) few=("${SMALLEST}") ;; esac              # (the description's arms: the smallest scene only)
    .venv/bin/python -m gsclab.launch --exp E098 --name "times/${way}" --module gsclab.fcgs_times --config "${ROOT}/configs/fcgs/e098.yaml" --output "outputs/E098/times/${way}" \
        --no-ledger --job-type time --tags "fcgs,memory,time" -- "way=${way}" ${few[@]+"${few[@]}"} < /dev/null || { echo "[$(date -u +%FT%T)] E098 ${way} failed"; exit 1; }
    echo "[$(date -u +%FT%T)] E098 ${way} done"
done
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_times
echo "[$(date -u +%FT%T)] E098 done"
