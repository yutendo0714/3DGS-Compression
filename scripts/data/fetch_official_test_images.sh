#!/usr/bin/env bash
# The undistorted images and poses of FCGS's official test list (100 scenes of DL3DV-GS-960P, imgs_undist), for the pictures' quality in E094
# (docs/experiments/E094_fcgs_combined_rates.md); the same tool and rules as E069's 500 scenes (gsclab.dl3dv_imgs, 2026-12-15). About 29 GB. Scenes already there are kept.
#   scripts/train/tmux_run.sh fetchtest scripts/data/fetch_official_test_images.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=
.venv/bin/python -m gsclab.dl3dv_imgs --list third_party/FCGS/dataset/hash_name_test.txt --name official_test100
rc=$?
echo "[$(date -u +%FT%T)] official test images: exit ${rc}"
exit "${rc}"
