#!/usr/bin/env bash
# E009 Stage B: run the Orbit-A probe (γ=0.5 is the one judged) on every listed run as soon
# as it has finished, unless its latent is collapsed at the end (E003's definition).
# docs/experiments/E009_orbit_adaptive_basis.md. Already probed runs are skipped.
#   scripts/train/tmux_run.sh e009b scripts/analysis/watch_E009B.sh <run dir> ...
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
healthy() { .venv/bin/python -c "import sys; from pathlib import Path; from gsclab.analysis.baselines import COLLAPSE_SHARE, latent_share; sys.exit(latent_share(Path('$1')) < COLLAPSE_SHARE)"; }
while :; do
    pending=0
    for run in "$@"; do
        out="outputs/E009/${run#outputs/E00?/}/orbit_adaptive.json"
        [[ -f "${out}" || -f "${out}.skipped" || -f "${out}.failed" ]] && continue
        if [[ -f "${run}/ledger.json" ]]; then
            if healthy "${run}"; then
                echo "[$(date -Is)] orbit_adaptive ${run}"
                .venv/bin/python -m gsclab.probes.orbit_adaptive --run "${run}" || { mkdir -p "$(dirname "${out}")"; touch "${out}.failed"; }
            else
                echo "[$(date -Is)] skip ${run}: latent collapsed at the end"
                mkdir -p "$(dirname "${out}")" && touch "${out}.skipped"
            fi
        else
            pending=1
        fi
    done
    [[ ${pending} -eq 0 ]] && break
    sleep 120
done
echo "[$(date -Is)] all listed runs handled"
