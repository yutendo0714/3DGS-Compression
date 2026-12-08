#!/usr/bin/env bash
# The bottom-up look at FCGS's attribute probability model (docs/RESEARCH_PLAN.md §7, 2026-12-08 09:45; descriptive;
# gsclab.probes.fcgs_headroom), on the first 2 training scenes only, lambda 4e-4, as a probe beside the queues
# (gsclab.gpuroom checked for 4 GB twice 30 s apart, then reserved in logs/gpu_reservations/fh070.json so that the
# queues count it while a setting runs: a 2-hour probe is not short; 12-08 10:12 the first start had no reservation
# and was stopped when E051's two queues filled the budget; gsclab.capped). In tmux:
#   scripts/train/tmux_run.sh fh070b scripts/analysis/probe_fcgs_headroom.sh   (fh070: the first start, stopped)
# Settings, each its own report in outputs/prelim/fcgs_headroom/:
#   look_g8_s1500    the quick look's setting (gate -8, 1,500 steps): noG and G on geo and feq
#   look_cc_g8_s1500 the same setting: noG, CC3, CC8 on geo
#   g2_s4000         gate -2, 4,000 steps (whether the quick look was limited by its fit): noG and G on geo, feq, fea
#   cc_g2_s4000      gate -2, 4,000 steps: noG, CC3, CC8 on geo
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
OUT=outputs/prelim/fcgs_headroom
RESERVATION=logs/gpu_reservations/fh070.json
NEED=4
mkdir -p "${OUT}" "$(dirname "${RESERVATION}")"
trap 'rm -f "${RESERVATION}"' EXIT
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "${NEED}" > /dev/null; }
run() {
    local name=$1; shift
    if [[ -f "${OUT}/${name}.done" ]]; then echo "[$(date -u +%FT%T)] ${name}: done before"; return; fi
    until room && sleep 30 && room; do sleep 120; done
    echo "{\"pid\": $$, \"gb\": ${NEED}}" > "${RESERVATION}"
    echo "[$(date -u +%FT%T)] ${name} starts (reserved ${NEED} GB)"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.capped --gpu-fraction 0.165 --threads 2 \
        --report-peak gsclab.probes.fcgs_headroom "${OUT}/${name}.json" --lam 4e-4 "$@" \
        2>&1 | grep --line-buffered -v -i "warning\|custom_fwd\|custom_bwd\|def forward\|def backward"
    local status=${PIPESTATUS[0]}
    rm -f "${RESERVATION}"
    if [[ ${status} -eq 0 ]]; then touch "${OUT}/${name}.done"; fi
    echo "[$(date -u +%FT%T)] ${name} ends (exit ${status})"
}
run look_g8_s1500 --gate -8 --steps 1500 --streams geo feq --arms noG G
run look_cc_g8_s1500 --gate -8 --steps 1500 --streams geo --arms noG CC3 CC8
run g2_s4000 --gate -2 --steps 4000 --streams geo feq fea --arms noG G
run cc_g2_s4000 --gate -2 --steps 4000 --streams geo --arms noG CC3 CC8
echo "[$(date -u +%FT%T)] fcgs headroom probe done"
