#!/usr/bin/env bash
# E091's GPU trial, part C (not used for anything): does the training loop repeat bit for bit, and does a killed one go on to
# the same readers? 40 steps whole, twice; then one killed after its record of step 25 and started again.
set -uo pipefail
cd /workspace/3DGS-Compression
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled PYTHONUNBUFFERED=1
OUT=/workspace/3DGS-Compression/outputs/E091/_trial
export GSCLAB_GPU_FRACTION=0.125 PYTHONPATH=/workspace/3DGS-Compression/src
run() { mkdir -p "$OUT/$1"; echo "[$(date -u +%FT%T)] $1"; exec .venv/bin/python -W ignore -m gsclab.fcgs_error_train configs/fcgs/e091.yaml \
    "data.model_path=$OUT/$1" "rows_dir=$OUT/rows" seed=0 mode=train steps=40 curve_every=20 log_every=5 save_every=10 train_scenes=2 \
    buffer_scenes=2 refresh_every=10 curve_scenes=1 dev_scenes=1; }
rm -rf "$OUT"/repeat_{a,b,c}
(run repeat_a) || exit 1
(run repeat_c) & pid=$!
until grep -q '"iteration": 25' "$OUT/repeat_c/metrics.jsonl" 2>/dev/null; do sleep 0.5; kill -0 $pid 2>/dev/null || exit 1; done
kill -9 $pid; wait $pid 2>/dev/null; echo "[$(date -u +%FT%T)] killed after step 25"; ls -la "$OUT/repeat_c"
(run repeat_c) || exit 1
.venv/bin/python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
import torch
out = Path(sys.argv[1])
def of(name):
    c = torch.load(out / name / "checkpoint.pt", map_location="cpu", weights_only=False)["readers"]
    m = [{k: v for k, v in json.loads(l).items() if k != "seconds"} for l in open(out / name / "metrics.jsonl")]
    r = json.loads((out / name / "results.json").read_text())["fcgs"]
    return c, m, r
a, c = of("repeat_a"), of("repeat_c")
same = all(torch.equal(v, c[0][x][s][k]) for x, per in a[0].items() for s, st in per.items() for k, v in st.items())
print("killed and resumed vs whole: readers equal", same, "records equal", a[1] == c[1], "dev bits equal", a[2]["dev_rows"] == c[2]["dev_rows"],
      c[2].get("earlier_attempt"))
print("seconds of 40 steps", a[2]["train_seconds"], "peak", a[2]["peak_gib"])
PY
echo "[$(date -u +%FT%T)] trial part C done"
