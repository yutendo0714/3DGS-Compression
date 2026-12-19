#!/usr/bin/env bash
# E089 (docs/experiments/E089_fcgs_center_offset.md): E084's M with each copied centre corrected by a learnt shared
# network (arm MO, gsclab.fcgs_center_offset: M's trained parameters frozen from E084's M_seed<s>_40k, only the centre
# network learns; configs/fcgs/e089.yaml, E084's values with 20,000 steps), against M:
#   1. the trial (outputs/E089/_trial, unlogged, used for nothing else): MO for 300 steps at full size from M seed 0;
#      the decode check on the first 200,000 rows of dev's first scene; the evaluation with the coder (the phase 2
#      code) on dev's heaviest scene (e4ef095f, every part) under the job's cap, whose FM bits must equal E084's
#      evaluation of that scene; stops unless all hold;
#   2. phase 1 (dev; descriptive): MO seeds 0 and 1 (each from E084's M of the same seed at 40,000 steps, which
#      seed 1 waits for; each run's end evaluates every dev part);
#   3. phase 2 (heldout100f, E086's set, as E088): waits until E086's fetch of heldout100f is complete and verifies the
#      files; MO seeds 0 and 1 on every part of heldout100f with the coder (mode=heldout); then the note's block
#      (M's evaluation on heldout100f is E088's, the same code).
# One job at a time beside the other queues (gsclab.gpuroom, 4 GB; checked twice 30 s apart; reserved in
# logs/gpu_reservations/e089.json; capped with GSCLAB_GPU_FRACTION). A job that stops without results is tried once
# more (a training whose checkpoint exists only evaluates: gsclab.fcgs_memory_train.finished). Resumable between
# jobs (a job itself restarts from its beginning).
#   scripts/train/tmux_run.sh e089 scripts/train/queue_E089.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e089.json
CONFIG=${ROOT}/configs/fcgs/e089.yaml
NEED=4
MODULE=gsclab.fcgs_center_offset
E084=${ROOT}/outputs/E084/phase1/lmb0.0004
OUT=outputs/E089
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
trap 'rm -f "${RESERVATION}"' EXIT
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
reserve() {
    until room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
stop() { echo "[$(date -u +%FT%T)] E089 $1: stopping"; release; exit 1; }
direct() {  # out, overrides...: the module itself (unlogged, the trial), capped, with its peak
    local out=$1; shift
    mkdir -p "${out}"
    GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_MODE=disabled \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.capped \
        --gpu-fraction "$(fraction "${NEED}")" --threads 4 --report-peak "${MODULE}" "${CONFIG}" \
        "data.model_path=${out}" "$@" < /dev/null
}
job() {  # name, tags, overrides...: one logged job (gsclab.launch), tried twice; 0 when its results exist
    local name=$1 tags=$2; shift 2
    local out="${OUT}/${name}"
    for attempt in 1 2; do
        [[ -f "${out}/results.json" ]] && break
        reserve "${NEED}"
        echo "[$(date -u +%FT%T)] E089 ${name} starts (reserved ${NEED} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${NEED}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.launch --exp E089 \
            --name "${name}" --module "${MODULE}" --config "${CONFIG}" --output "${out}" --no-ledger \
            --tags "fcgs,memory,centre-offset,${tags}" -- "$@" < /dev/null
        release
    done
    [[ -f "${out}/results.json" ]] && echo "[$(date -u +%FT%T)] E089 ${name} done"
}
idle() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --idle > /dev/null 2>&1; }   # no claim while waiting
wait_for() {  # file: until it exists (another queue's run); claims no GPU room while it waits
    [[ -f "$1" ]] && return 0
    echo "[$(date -u +%FT%T)] E089 waits for $1"
    idle
    until [[ -f "$1" ]]; do sleep 600; done
}
fetched() {  # 0 when E086's fetch of heldout100f is complete (every scene of the draw hashed in its manifest)
    CUDA_VISIBLE_DEVICES= .venv/bin/python - <<'PY'
import json
import sys

from gsclab.dl3dv_gs_heldout_late import more

draw, manifest = more.path_of("heldout100f"), more.manifest_of("heldout100f")
if not draw.exists() or not manifest.exists():
    sys.exit(1)
rows = json.loads(draw.read_text())["scenes"]
record = json.loads(manifest.read_text())["scenes"]
sys.exit(0 if all(record.get(r["scene_id"], {}).get("ply_sha256") for r in rows) else 1)
PY
}

# ---------------------------------------------------------------- 1. the trial (not used for anything)
TRIAL=${ROOT}/${OUT}/_trial
if [[ ! -f "${TRIAL}/checked" ]]; then
    wait_for "${E084}/M_seed0_40k/checkpoint.pt"
    reserve "${NEED}"
    echo "[$(date -u +%FT%T)] E089 trial starts"
    [[ -f "${TRIAL}/MO/results.json" ]] || direct "${TRIAL}/MO" arm=MO seed=0 steps=300 dev_every=300 \
        dev_scenes=1 log_every=50 final_eval=false "init_checkpoint=${E084}/M_seed0_40k/checkpoint.pt"
    [[ -f "${TRIAL}/MO/results.json" ]] || stop "trial: MO's 300 steps failed"
    [[ -f "${TRIAL}/decode_MO/results.json" ]] || direct "${TRIAL}/decode_MO" arm=MO seed=0 mode=decode_check \
        dev_scenes=1 decode_rows=200000 "checkpoint=${TRIAL}/MO/checkpoint.pt"
    [[ -f "${TRIAL}/eval_MO/results.json" ]] || direct "${TRIAL}/eval_MO" arm=MO seed=0 mode=heldout scene_set=dev \
        scene=e4ef095f "checkpoint=${TRIAL}/MO/checkpoint.pt"
    release
    .venv/bin/python - "${TRIAL}" "${E084}/M_seed0_40k/results.json" <<'PY' || stop "trial: a check failed"
import json
import sys
from pathlib import Path

trial = Path(sys.argv[1])
info = json.loads((trial / "MO" / "results.json").read_text())["fcgs"]
curve = [json.loads(line) for line in (trial / "MO" / "metrics.jsonl").read_text().splitlines() if line.strip()]
steps = [r for r in curve if "bits_per_gaussian" in r]
dev = [r for r in curve if "test_dev_bits" in r]
print(f"trial MO: {info['train_seconds']} s,", info["head_parameters"], "bits per Gaussian",
      round(steps[0]["bits_per_gaussian"], 3), "->", round(steps[-1]["bits_per_gaussian"], 3),
      "(FM", round(steps[-1]["fm_bits_per_gaussian"], 3), ") dev", dev[-1])
assert dev and dev[-1]["test_dev_bits"] > 0
check = json.loads((trial / "decode_MO" / "results.json").read_text())["fcgs"]
print("trial decode check:", check["all_equal"], {sid: {s: (v[s]["symbols_equal"], v[s]["memory_equal"], v[s]["bytes"])
                                                       for s in ("fea", "feq", "geo")} for sid, v in check["dev"].items()})
assert check["all_equal"]
ev = json.loads((trial / "eval_MO" / "results.json").read_text())["fcgs"]["scenes"]
ref = json.loads(Path(sys.argv[2]).read_text())["fcgs"]["dev"]
(sid, v), = ev.items()
worst = max(abs(v[s]["fm"] - ref[sid][s]["fm"]) / ref[sid][s]["fm"] for s in ("fea", "feq", "geo"))
print(f"trial evaluation {sid[:12]}: peak {v['peak_gib']} GiB; " + "; ".join(
    f"{s} MO {v[s]['ideal']:.0f} coded {v[s]['coded']:.0f} FM {v[s]['fm']:.0f} FM coded {v[s]['coded_fm']:.0f}"
    for s in ("fea", "feq", "geo")) + f"; FM against E084's evaluation {worst:.1e}")
assert worst < 1e-6 and v["peak_gib"] < 3.9
PY
    date -u +%FT%T > "${TRIAL}/checked"
    echo "[$(date -u +%FT%T)] E089 trial passed (MO: 300 steps at full size, the decode check, the coded evaluation of dev's heaviest scene)"
fi

# ---------------------------------------------------------------- 2. phase 1 (dev; descriptive)
for seed in 0 1; do
    wait_for "${E084}/M_seed${seed}_40k/checkpoint.pt"
    job "phase1/lmb0.0004/MO_seed${seed}" phase1 arm=MO seed=${seed} \
        "init_checkpoint=${E084}/M_seed${seed}_40k/checkpoint.pt" || stop "phase 1: MO seed ${seed} failed twice"
done
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_center_offset

# ---------------------------------------------------------------- 3. phase 2 (heldout100f, E086's set)
told=""
until fetched; do
    [[ -z ${told} ]] && echo "[$(date -u +%FT%T)] E089 waits for E086's fetch of heldout100f" && told=1 && idle
    sleep 1800
done
.venv/bin/python -m gsclab.dl3dv_gs_heldout_late verify heldout100f || stop "heldout100f's files do not verify"
echo "[$(date -u +%FT%T)] E089 heldout100f verified"
for seed in 0 1; do
    job "phase2/lmb0.0004/MO_seed${seed}" phase2 arm=MO seed=${seed} mode=heldout scene_set=heldout100f \
        "checkpoint=${ROOT}/${OUT}/phase1/lmb0.0004/MO_seed${seed}/checkpoint.pt" \
        || stop "phase 2: MO seed ${seed} failed twice"
done
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_center_offset
echo "[$(date -u +%FT%T)] E089 done"
