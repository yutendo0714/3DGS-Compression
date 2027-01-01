#!/usr/bin/env bash
# The check that E100's note asks for before its first scene (docs/experiments/E100_spz_base.md, the correction of 2026-12-28 14:56): dev's smallest scene under the untaught head of seed 0 in both forms,
# plain passes (gsclab.spz_base) and fused kernels (gsclab.fcgs_fused, the form of queue_E100.sh). With the weights it begins with, still, the sizes must be less than 0.05 % apart; learning inside the
# scene, less than 0.2 %. Then outputs/E100/forms_agree is written, and the autopilot (configs/autopilot.yaml) starts the queue. A guest beside the queues.
#   scripts/train/tmux_run.sh e100check scripts/train/check_E100.sh
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
CONFIG=${ROOT}/configs/fcgs/e100.yaml
OUT=outputs/E100
HEAD=VPADKGL.att+AT-FM
ARMS="${HEAD},${HEAD}@head=1e-3+fresh=1+mean=1+replay=3+geo:head=3e-3"                          # (queue_E100.sh's MEMORY_HEAD and FRESH)
MARGINALS=${ROOT}/${OUT}/marginals/seed0.pt UNTAUGHT=${ROOT}/${OUT}/untaught/seed0.pt
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4 GSCLAB_RAM_RANK=1 GSCLAB_RAM_MARGIN=6 GUARD_READINGS=5 AFTER_KILL=again
say() { echo "[$(date -u +%FT%T)] E100 check: $*"; }
[[ -f ${UNTAUGHT} ]] || CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python -m gsclab.spz_base untaught "${CONFIG}" seed=0 "marginals=${MARGINALS}" "checkpoint=${UNTAUGHT}" || { say "no untaught head"; exit 1; }
for form in fused plain; do
    module=gsclab.fcgs_fused by=(by=spz_base)
    [[ ${form} == plain ]] && module=gsclab.spz_base by=()
    for attempt in 1 2 3; do
        [[ -f ${OUT}/forms/${form}/results.json ]] && break
        until .venv/bin/python -m gsclab.main_memory room 3 > /dev/null; do sleep 120; done
        say "${form} (attempt ${attempt})"
        GSCLAB_GPU_FRACTION=0.125 scripts/analysis/hand_probes/ops/patient_run_ranked.sh e100_guest 3 120 \
            .venv/bin/python -m gsclab.launch --exp E100 --name "forms/${form}" --module "${module}" --config "${CONFIG}" --output "${OUT}/forms/${form}" --no-ledger --tags "spz,memory,without-fm,check" -- \
            "${by[@]}" mode=scenes seed=0 scene_set=dev scene=23a1c8101358 "marginals=${MARGINALS}" "checkpoint=${UNTAUGHT}" "arms=${ARMS}"
        say "${form}: exit $?"
    done
done
.venv/bin/python - "${OUT}" "${ARMS}" <<'PY' || { say "failed: the queue does not start"; exit 1; }
import json, sys
from pathlib import Path

out, arms = Path(sys.argv[1]), sys.argv[2].split(",")
scene = {f: next(iter(next(iter(json.loads((out / f"forms/{f}/results.json").read_text()).values()))["scenes"].values())) for f in ("plain", "fused")}
size = {f: [sum(v["coded"][a] for v in r.values() if isinstance(v, dict) and "coded" in v) for a in arms] for f, r in scene.items()}
apart = [100 * (b / a - 1) for a, b in zip(size["plain"], size["fused"])]
print(f"fused against plain, %: still {apart[0]:+.4f} (line 0.05), learning {apart[1]:+.4f} (line 0.2); bytes a Gaussian {[round(v / 8 / scene['plain']['gaussians'], 3) for v in size['plain']]}")
held = abs(apart[0]) < 0.05 and abs(apart[1]) < 0.2
if held:
    (out / "forms_agree").write_text(json.dumps({"still": apart[0], "learning": apart[1]}) + "\n")
sys.exit(not held)
PY
say "done"
