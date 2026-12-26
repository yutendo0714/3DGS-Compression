#!/usr/bin/env bash
# heldout100f (E086's rule; shared by E091, E088 and E089) drawn, fetched and verified ahead of the queues that read it, with the
# same commands as scripts/train/queue_E086.sh (which then only finds it done).
#   scripts/train/tmux_run.sh fetch100f scripts/data/fetch_heldout100f.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=
STAGING=/datasets/_dl3dv_gs_staging_heldout100f
[[ -f configs/fcgs/heldout100f.json ]] || .venv/bin/python -m gsclab.dl3dv_gs_heldout_late draw heldout100f || exit 1
.venv/bin/python -m gsclab.dl3dv_gs_heldout_late fetch heldout100f --staging "${STAGING}" \
    || .venv/bin/python -m gsclab.dl3dv_gs_heldout_late fetch heldout100f --staging "${STAGING}" || exit 1
.venv/bin/python -m gsclab.dl3dv_gs_heldout_late verify heldout100f
rc=$?
echo "[$(date -u +%FT%T)] heldout100f: verify exit ${rc}"
exit "${rc}"
