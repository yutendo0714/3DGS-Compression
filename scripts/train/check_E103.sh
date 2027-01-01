#!/usr/bin/env bash
# The last look before E103's official pictures (docs/experiments/E103_restored_values.md, addendum 1): once both trainings are there, the final networks go through the judging run on two of dev's scenes at 16e-4,
# every kind once. Where the scene's layer on `near` takes at least 80 % of the pictures' error away in both scenes and with both seeds, outputs/E103/pictures_allowed is written, and the autopilot (or wait_E103.sh) starts the
# queue. Anything less says that something is broken on the way from the training to the pictures (the same form took 87 and 90 % away with a network of 5,000 steps): nothing starts, and the log says so.
#   scripts/train/tmux_run.sh e103check scripts/train/check_E103.sh [guest's name, default e092_guest] [GB of the card, default 5]
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
NAME=${1:-e092_guest} GB=${2:-5}
OUT=outputs/E103 RUN=quality/dev/lmb0.0016
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4            # (all as queue_E103.sh)
export GSCLAB_RAM_MARGIN=5 GSCLAB_RAM_RANK=1 GUARD_READINGS=9 AFTER_KILL=again
written() { git show HEAD:docs/experiments/E103_restored_values.md | grep -q "追補1（"; }                # (the addendum is committed: the forms that this look and the pictures use)
until [[ -f ${OUT}/train/seed0/results.json && -f ${OUT}/train/seed1/results.json && ! -e logs/gpu_reservations/${NAME}.json ]] && written; do sleep 20; done
arm() { echo "$1: {net: ${ROOT}/${OUT}/train/seed$2/checkpoint.pt, kind: $3, layer: true}"; }
arms="{$(arm near_seed0 0 near), $(arm near_seed1 1 near), $(arm means 0 means), $(arm own_seed0 0 own), $(arm dict_seed0 0 dict), $(arm pooled_seed0 0 pooled)}"
for attempt in 1 2 3; do
    [[ -f ${OUT}/${RUN}/results.json ]] && break
    .venv/bin/python -m gsclab.main_memory wait "$$" 4 "E103's look at the final networks"
    echo "[$(date -u +%FT%T)] E103 ${RUN} (a guest of ${GB} GB, attempt ${attempt})"
    GSCLAB_GPU_FRACTION=$(awk -v n="${GB}" 'BEGIN { printf "%.3f", n / 24 }') scripts/analysis/hand_probes/ops/patient_run_ranked.sh "${NAME}" "${GB}" 12 \
        .venv/bin/python -m gsclab.launch --exp E103 --name "${RUN}" --module gsclab.fcgs_restorer --config "${ROOT}/configs/fcgs/e103.yaml" --output "${OUT}/${RUN}" --no-ledger \
        --tags "fcgs,memory,restorer" -- mode=quality lam=0.0016 scene_set=dev scene=23a1c8101358,15b4cbbd8cbe "arms=${arms}"
done
.venv/bin/python -m gsclab.main_memory drop "$$"
CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python - "${OUT}" "${RUN}" <<'PY' || { echo "[$(date -u +%FT%T)] E103 check failed: the official pictures do not start"; exit 1; }
import datetime, json, sys
from pathlib import Path

from gsclab.analysis.fcgs_restored_colours import left

out, run = Path(sys.argv[1]), sys.argv[2]
scenes = json.loads((out / run / "results.json").read_text())["restorer"]["scenes"]
gone = {sid[:12]: {a: round(100 * (1 - left(v["errors"], r["arms"]["fcgs"]["errors"])), 2) for a, v in r["arms"].items() if a != "fcgs"} for sid, r in scenes.items()}
sent = {sid[:12]: {a: round(b / 1000, 1) for a, b in r["bytes"].items()} for sid, r in scenes.items()}
print(json.dumps({"gone (%)": gone, "kB": sent}))
held = len(scenes) == 2 and all(v[f"near_seed{s}"] >= 80 for v in gone.values() for s in (0, 1))
if held:
    at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    (out / "pictures_allowed").write_text(f"{at}: both trainings are there, addendum 1 is written, and the final networks went through the judging run on two dev scenes (scripts/train/check_E103.sh): {json.dumps(gone)}\n")
sys.exit(not held)
PY
echo "[$(date -u +%FT%T)] E103 check done: the official pictures may start"
