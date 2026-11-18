#!/usr/bin/env bash
# E029: E026's per-anchor step headroom on the held-out scenes' O3 runs (docs/experiments/E029_reco_heldout.md).
# Nothing is trained. Runs beside the E023 pool, one probe at a time, as each O3 run of E023 finishes:
# - each probe is capped at 0.4x its scene's estimated training peak (the gb of the E023 job file);
# - it starts only when that fits next to the pool's reservations and the GPU's reported use (gsclab.gpuroom);
#   probes that do not fit now are tried again in the next round (every 2 minutes), so small scenes go first;
# - a run that fails is retried once with a 1.5x cap, then left out until the queue is restarted.
# Resumable: runs with outputs/E029/.../step_sources.json are skipped.
#   scripts/train/tmux_run.sh e029 scripts/analysis/queue_E029.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E023.jobs.jsonl
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
declare -A TRIES
RUNS=$(.venv/bin/python - "${JOBS}" <<'EOF'
import json, sys
for line in open(sys.argv[1]):
    job = json.loads(line)
    if "/orbit_" in job["id"]:
        print("outputs/E023/" + job["id"], round(0.4 * job["gb"], 2))
EOF
)
echo "[$(date -u +%FT%T)] E029 queue: $(echo "${RUNS}" | wc -l) runs, card ${CARD_GB} GB"
while :; do
    open=0
    while read -r run need; do
        [[ -f "outputs/E029/${run#outputs/}/step_sources.json" ]] && continue
        tries=${TRIES[$run]:-0}
        (( tries >= 2 )) && continue
        open=$((open + 1))
        [[ -f "${run}/results.json" ]] || continue
        (( tries == 1 )) && need=$(awk -v n="${need}" 'BEGIN { print n * 1.5 }')
        .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "${need}" > /dev/null || continue
        fraction=$(awk -v n="${need}" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }')
        echo "[$(date -u +%FT%T)] E029 probe ${run} (cap ${need} GB, fraction ${fraction})"
        if nice -n 10 .venv/bin/python -m gsclab.capped --gpu-fraction "${fraction}" --threads 2 \
                gsclab.probes.step_sources_heldout "${run}"; then
            .venv/bin/python -m gsclab.analysis.reco_heldout
        else
            TRIES[$run]=$((tries + 1))
            echo "[$(date -u +%FT%T)] E029 failed (${TRIES[$run]}/2): ${run}"
        fi
    done <<< "${RUNS}"
    (( open == 0 )) && break
    sleep 120
done
echo "[$(date -u +%FT%T)] E029 queue done"
