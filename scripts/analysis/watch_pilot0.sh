#!/usr/bin/env bash
# Run the E002 Pilot-0 probe on each given E001 run as soon as that run has finished
# (ledger.json is written by gsclab.launch after results.json). Already probed runs are
# skipped; a failed probe leaves pilot0.json.failed and is not retried.
#   scripts/train/tmux_run.sh pilot0-watch scripts/analysis/watch_pilot0.sh outputs/E001/<ds>/<scene>/int_lmb<λ> ...
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

while :; do
    pending=0
    for run in "$@"; do
        out="outputs/E002/${run#outputs/E001/}/pilot0.json"
        [[ -f "${out}" || -f "${out}.failed" ]] && continue
        if [[ -f "${run}/ledger.json" ]]; then
            echo "[$(date -Is)] pilot0 ${run}"
            if ! .venv/bin/python -m gsclab.probes.pilot0 --run "${run}"; then
                mkdir -p "$(dirname "${out}")" && touch "${out}.failed"
                echo "[$(date -Is)] pilot0 FAILED ${run}"
            fi
        else
            pending=1
        fi
    done
    [[ ${pending} -eq 0 ]] && break
    sleep 60
done
echo "[$(date -Is)] all requested runs probed"
