#!/usr/bin/env bash
# e100_fresh_look.sh rows | measure [scene]: a first look before E100 is registered. Is there anything to be had on SPZ's symbols at all? A head that no scene has taught grows inside one dev
# scene, with and without the memory, against one fixed mixture a channel (fitted to twelve training scenes' drawn rows). Nothing of it goes into E100's verdict.
#   rows      the twelve scenes' row files and the channels' mixtures (the CPU only)
#   measure   the scene (as a guest of the card: 3 GB)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
OUT=outputs/E100/_trial/fresh_look
mkdir -p "${OUT}"
export PYTHONPATH=src PYTHONUNBUFFERED=1
CONFIG=configs/fcgs/e100.yaml
if [ "$1" = rows ]; then
  .venv/bin/python -m gsclab.spz_base rows "${CONFIG}" split=train scenes=12 rows_dir="${OUT}/rows" workers=3 || exit 1
  exec .venv/bin/python -m gsclab.spz_base marginals "${CONFIG}" rows_dir="${OUT}/rows" marginals="${OUT}/marginals.pt"
fi
SCENE="${2:-23a1c8101358}"
.venv/bin/python - "${OUT}" <<'P' || exit 1
import sys
from pathlib import Path

import torch

from gsclab import fcgs_combined_train as CT
from gsclab import spz_base as SB
from gsclab.fcgs_error_train import states
from gsclab.fcgs_memory_train import load_config

out = Path(sys.argv[1])
cfg = load_config("configs/fcgs/e100.yaml", [f"marginals={out / 'marginals.pt'}"])
SB.install(cfg)
torch.save({"readers": states(CT.readers_of(cfg["arms"].split(","), "R", 0, cfg)), "cfg": cfg}, out / "untaught.pt")
P
LEARN="@head=1e-3+fresh=1+mean=1+replay=3+geo:head=3e-3"
exec .venv/bin/python -m gsclab.spz_base "${CONFIG}" mode=scenes scene_set=dev scene="${SCENE}" checkpoint="${OUT}/untaught.pt" \
  marginals="$(pwd)/${OUT}/marginals.pt" arms="VPADKGL.att+AT-FM${LEARN},FAKG.att-FM${LEARN}" data.model_path="${OUT}/${SCENE}"
