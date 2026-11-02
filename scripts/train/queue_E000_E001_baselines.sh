#!/usr/bin/env bash
# E000 (Scaffold-GS 15K, shared by every codec) + E001 (official COSA-GS integer codec,
# 15K+30K, five rate points per scene). Ordered so that the pilot scenes of
# docs/RESEARCH_PLAN.md get checkpoints first. Resumable: finished jobs are skipped.
#   scripts/train/tmux_run.sh baselines scripts/train/queue_E000_E001_baselines.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=(.venv/bin/python -m gsclab.jobs)

scaffold() { "${JOBS[@]}" scaffold --dataset "$1" --scenes "${@:2}"; }
cosa_int() { local dataset="$1" scene="$2"; shift 2
             "${JOBS[@]}" cosa --variant int --dataset "${dataset}" --scenes "${scene}" --lambdas "$@"; }

# Phase A: one mid-rate point per pilot scene (first int-codec validation on playroom)
scaffold deep_blending playroom;  cosa_int deep_blending playroom 0.004
scaffold deep_blending drjohnson; cosa_int deep_blending drjohnson 0.004
scaffold mipnerf360 bicycle;      cosa_int mipnerf360 bicycle 0.002
scaffold mipnerf360 garden;       cosa_int mipnerf360 garden 0.002
scaffold mipnerf360 room;         cosa_int mipnerf360 room 0.002

# Phase B: remaining rate points of the pilot scenes
cosa_int deep_blending playroom 0.001 0.002 0.008 0.016
cosa_int deep_blending drjohnson 0.001 0.002 0.008 0.016
cosa_int mipnerf360 bicycle 0.0006 0.001 0.004 0.008
cosa_int mipnerf360 garden 0.0006 0.001 0.004 0.008
cosa_int mipnerf360 room 0.0006 0.001 0.004 0.008

# Phase C: every other benchmark scene at all five rate points
for scene in bonsai counter flowers kitchen stump treehill; do
    scaffold mipnerf360 "${scene}"
    cosa_int mipnerf360 "${scene}" 0.0006 0.001 0.002 0.004 0.008
done
for scene in train truck; do
    scaffold tandt "${scene}"
    cosa_int tandt "${scene}" 0.001 0.002 0.004 0.008 0.016
done
