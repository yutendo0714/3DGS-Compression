#!/usr/bin/env bash
# E094's pictures (docs/experiments/E094_fcgs_combined_rates.md): FCGS's own test list (100 scenes) as FCGS decodes it at lambda 1e-4, 4e-4 and 16e-4, and
# uncompressed, on the test views: PSNR, SSIM, LPIPS (gsclab.fcgs_rate_quality). Nothing here depends on the arm that writes the symbols: once for all of them.
# A guest beside the queues (ops/patient_run_ranked.sh); finished scenes are kept.
#   scripts/train/tmux_run.sh e094quality scripts/train/queue_E094_quality.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
OUT=outputs/E094/quality/official
NEED=3                                        # (dev's scene of 4.48 M Gaussians does not fit into 2.5)
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4        # (as queue_E092_rows.sh: freed tensors leave the RAM)
export GSCLAB_RAM_MARGIN=5 GSCLAB_RAM_RANK=1 # (a scene is read once the main memory has room for it; a measurement that waits goes first: gsclab.main_memory)
export GUARD_READINGS=5 AFTER_KILL=again      # (when the card is too full: after the hand probes, before the trainings)
images() { .venv/bin/python -c "
import json, sys
from pathlib import Path
from gsclab import dl3dv_imgs as di
sys.exit(not all(di.complete(*s) for s in di.listed(Path('third_party/FCGS/dataset/hash_name_test.txt'))))"; }
until images; do sleep 300; done
for attempt in 1 2 3 4 5 6; do
    [[ -f "${OUT}/results.json" ]] && break
    echo "[$(date -u +%FT%T)] E094 pictures (attempt ${attempt})"
    GSCLAB_GPU_FRACTION=$(awk -v n="${NEED}" 'BEGIN { printf "%.4f", n / 24 - 0.004 }') scripts/analysis/hand_probes/ops/patient_run_ranked.sh \
        e094_quality "${NEED}" 120 .venv/bin/python -m gsclab.launch --exp E094 --name quality/official --module gsclab.fcgs_rate_quality \
        --config "${ROOT}/configs/fcgs/e094_quality.yaml" --output "${OUT}" --no-ledger --tags "fcgs,rates,quality" -- scene_set=official give_way=e094_quality
done
[[ -f "${OUT}/results.json" ]] || { echo "[$(date -u +%FT%T)] E094 pictures failed six times"; exit 1; }
echo "[$(date -u +%FT%T)] E094 pictures done"
