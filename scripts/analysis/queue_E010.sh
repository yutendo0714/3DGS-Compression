#!/usr/bin/env bash
# E010: Pilot 0 headroom at every rate point (docs/experiments/E010_headroom_vs_rate.md).
# Population: E001 official int curves with five points; reference: E004 F2 (deep_blending).
# Resumable: runs with an existing outputs/E010/.../pilot0.json are skipped.
#   scripts/train/tmux_run.sh e010 scripts/analysis/queue_E010.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
probe() {
    local run="$1" out="outputs/E010/${1#outputs/*/}"
    [[ -f "${out}/pilot0.json" ]] && { echo "[E010] skip ${run}"; return; }
    [[ -f "${run}/ledger.json" ]] || { echo "[E010] not finished: ${run}"; return; }
    .venv/bin/python -m gsclab.probes.pilot0 --run "${run}" --exp E010 || echo "[E010] failed: ${run}"
}
for scene in playroom drjohnson; do
    for lam in 0.001 0.002 0.004 0.008 0.016; do probe "outputs/E001/deep_blending/${scene}/int_lmb${lam}"; done
done
for scene in bicycle garden room bonsai counter flowers; do
    for lam in 0.0006 0.001 0.002 0.004 0.008; do probe "outputs/E001/mipnerf360/${scene}/int_lmb${lam}"; done
done
for scene in playroom drjohnson; do
    for lam in 0.001 0.002 0.004 0.008 0.016; do probe "outputs/E004/deep_blending/${scene}/xint_lmb${lam}_round_seed0"; done
done
