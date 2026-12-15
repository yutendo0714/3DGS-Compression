#!/usr/bin/env bash
# E074 phase 2 (docs/experiments/E074_fcgs_geo_context.md, section 第2段, fixed 12-14 12:45), lane c. Start it only
# when phase 1's rule sends V* to phase 2 (python -m gsclab.analysis.fcgs_geo_context); V* is the argument and is
# checked against the rule here:
#   1. the trial (outputs/E074/_trial2, unlogged, used for nothing else): VD on V*'s query for 300 steps at full size
#      and its decode check (dev's first scene, first part), then, on dev's first scene (2.4M Gaussians: two 1M parts),
#      the held-out evaluation's code with the trial's VD and with E069's FM (lambda 4e-4, seed 0), and the timed
#      decoder (the trial's VD against phase 1's G0, one round); no held-out scene is read;
#   2. phase 2's jobs (scripts/train/lib_E074_phase2.sh), shared with lane d (queue_E074d.sh, which starts them
#      once this trial has passed);
#   3. the analysis (python -m gsclab.analysis.fcgs_geo_heldout).
# Reserved in logs/gpu_reservations/e074c.json. The trial reserves 5 GB: VD's training is capped at 5 GB (the
# dictionary's attention on V*'s eight groups; see DICT_NEED in lib_E074_phase2.sh), its other steps at 4 GB, the
# share their jobs keep.
#   scripts/train/tmux_run.sh e074c scripts/train/queue_E074c.sh G3
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
LANE=c
RESERVATION=logs/gpu_reservations/e074c.json
VSTAR=${1:?"V*: the context arm phase 1's rule chose"}
trap 'rm -f "${RESERVATION}"' EXIT
.venv/bin/python - "${VSTAR}" <<'PY' || { echo "[$(date -u +%FT%T)] E074 phase 2: phase 1's rule does not send ${VSTAR} to phase 2: stopping"; exit 1; }
import sys
from gsclab.analysis.fcgs_geo_context import readings, runs
r = readings(runs())
sys.exit(0 if r and r["phase2"] and r["best"] == sys.argv[1] else 1)
PY
source scripts/train/lib_E074_phase2.sh
echo "[$(date -u +%FT%T)] E074 phase 2 starts (V* = ${VSTAR}, queue e074c)"

direct() {  # GB, out, overrides...: the module itself (unlogged, the trial), capped at GB, with its peak
    local gb=$1 out=$2; shift 2
    mkdir -p "${out}"
    GSCLAB_GPU_FRACTION=$(fraction "${gb}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_MODE=disabled \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.capped \
        --gpu-fraction "$(fraction "${gb}")" --threads 4 --report-peak gsclab.fcgs_geo_heldout "${CONFIG}" \
        "data.model_path=${out}" "v_star=${VSTAR}" "$@" < /dev/null
}

# ---------------------------------------------------------------- 1. the trial (not used for anything)
TRIAL=${ROOT}/outputs/E074/_trial2
G0=${ROOT}/outputs/E074/explore/lmb0.0004/G0_seed0/checkpoint.pt
FM=${ROOT}/outputs/E069/lmb0.0004/FM_seed0_80k/checkpoint.pt
if [[ ! -f "${TRIAL}/checked" ]]; then
    reserve "${DICT_NEED}"
    echo "[$(date -u +%FT%T)] E074 phase 2 trial starts"
    [[ -f "${TRIAL}/train/results.json" ]] || direct "${DICT_NEED}" "${TRIAL}/train" arm=VD lam=0.0004 seed=0 steps=300 \
        dev_every=300 dev_scenes=1 log_every=50 final_eval=false
    if [[ ! -f "${TRIAL}/train/results.json" ]]; then
        echo "[$(date -u +%FT%T)] E074 phase 2 trial: training failed: stopping"; release; exit 1
    fi
    [[ -f "${TRIAL}/decode/results.json" ]] || direct "${NEED}" "${TRIAL}/decode" arm=VD lam=0.0004 seed=0 mode=decode_check \
        "checkpoint=${TRIAL}/train/checkpoint.pt" dev_scenes=1
    [[ -f "${TRIAL}/heldout/results.json" ]] || direct "${NEED}" "${TRIAL}/heldout" arm=VD lam=0.0004 seed=0 mode=heldout \
        "checkpoint=${TRIAL}/train/checkpoint.pt" scene_set=dev limit=1
    [[ -f "${TRIAL}/fm/results.json" ]] || direct "${NEED}" "${TRIAL}/fm" arm=FM lam=0.0004 seed=0 mode=heldout_fm \
        "checkpoint=${FM}" scene_set=dev limit=1
    [[ -f "${TRIAL}/time/results.json" ]] || direct "${NEED}" "${TRIAL}/time" arm=VD lam=0.0004 seed=0 mode=decode_time \
        "checkpoint=${TRIAL}/train/checkpoint.pt" "reference_checkpoint=${G0}" dev_scenes=1 repeats=1
    release
    .venv/bin/python - "${TRIAL}" <<'PY' || { echo "[$(date -u +%FT%T)] E074 phase 2 trial: a check failed: stopping"; exit 1; }
import json
import sys
from pathlib import Path

from gsclab.fcgs_bridge import read_gaussians_cpu
from gsclab.fcgs_train import scene_id, splits

trial = Path(sys.argv[1])
read = lambda name: json.loads((trial / name / "results.json").read_text())["fcgs_geo"]   # noqa: E731
train, check, held, fm, timed = (read(n) for n in ("train", "decode", "heldout", "fm", "time"))
curve = [json.loads(line) for line in (trial / "train" / "metrics.jsonl").read_text().splitlines() if line.strip()]
steps = [r for r in curve if "bits_geo" in r]
first = splits()["dev"][0]
n = read_gaussians_cpu(first)[0].shape[0]
print("trial train:", train["arm"], train["form"], train["groups"], train["geometry"], train["extra_parameters"],
      f"{train['train_seconds']} s for 300 steps", "first/last geo bits per Gaussian",
      round(steps[0]["bits_geo"], 3), round(steps[-1]["bits_geo"], 3), "entries", steps[-1].get("entries_geo"))
print("trial decode check:", check["dev"])
geo = held["total"]["geo"]
print("trial held-out code on", scene_id(first)[:12], f"({n:,} Gaussians):", "geo ideal / coded bits",
      round(geo["ideal"]), geo["coded"], f"coded / ideal {geo['coded'] / geo['ideal']:.4f}")
print("trial FM:", {s: (round(fm["total"][s]["ideal"]), fm["total"][s]["coded"]) for s in ("fea", "feq", "geo")})
print("trial decode time:", {k: (round(v["seconds"], 2), round(v["geometry_seconds"], 2)) for k, v in timed["subjects"].items()},
      "ratio", round(timed["ratio"], 2))
assert check["all_equal"], "decode check: not exact"
assert timed["all_equal"], "timed decoder: not exact"
assert held["total"]["gaussians"] == n == fm["total"]["gaussians"] == geo["rows"], "parts: not the scene's"
assert 0.99 < geo["coded"] / geo["ideal"] < 1.02, "coded and ideal bits apart"
PY
    date -u +%FT%T > "${TRIAL}/checked"
    echo "[$(date -u +%FT%T)] E074 phase 2 trial passed (VD 300 steps at full size, its decode check, the held-out code and the timed decoder exact on a 2.4M-Gaussian dev scene)"
fi

# ---------------------------------------------------------------- 2-3. the jobs, the analysis
phase2 || { echo "[$(date -u +%FT%T)] E074 phase 2: a job failed twice: stopping (queue e074c)"; exit 1; }
.venv/bin/python -m gsclab.analysis.fcgs_geo_heldout
echo "[$(date -u +%FT%T)] E074 phase 2 done (queue e074c)"
