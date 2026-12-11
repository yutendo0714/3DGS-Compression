#!/usr/bin/env bash
# E071's trial (docs/experiments/E071_final_eval_geo.md), not used for any verdict and its numbers not read: every
# stage of GD's jobs at full size under the production caps (the 12-08 lesson: a capped job fails at its cap, so the
# trial runs each stage at the real size). GD (gsclab.models.cosa_orbit_geo with E047's GD6, the production job's
# config and overrides from gsclab.jobs.cosa_job) on tandt/train and deep_blending/playroom (highest lambda, seed 0),
# the two datasets the development never ran GD on, at the config's resolution for 600 iterations with the final
# offset-mask prune at 400 (so training, the prune, encoding, decoding and the evaluation all run), each under GD's
# 30k share; then the A stage's job (gsclab.anneal_run's command) for 20 iterations from the train trial under GD's
# A share. Each: the ledger, decode_check, the shared-parts check (GD6's values), the peak memory. Run directly
# without W&B; the run directories are removed afterwards (logs kept in outputs/E071/_trial/logs);
# outputs/E071/_trial/checked is written when it passes. Run by the queue, or by hand as a short probe:
#   scripts/train/trial_E071.sh
# 12-11 21:00: bicycle (16.5 and 17.5 GB) was taken out. With E069's two queues holding 8 GB, a gap that large opens
# only after E069's runs, and the trial gates every job; the larger scenes' shares rest on O3's peaks plus GD's margin
# (the note), with the queue's retry at 1.5 GB more.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e071_trial.json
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
ROOT=$(pwd)
TRIAL=outputs/E071/_trial
MARK="${TRIAL}/checked"
[[ -f "${MARK}" ]] && exit 0
mkdir -p "${TRIAL}/logs"

job_args() {  # dataset scene lambda out: the production GD job's module, config and overrides (NUL-separated), shortened
    .venv/bin/python - "$@" <<'PY'
import json
import sys
from pathlib import Path
from gsclab.analysis import final_geo as fg
from gsclab.jobs import cosa_job
dataset, scene, lam, out = sys.argv[1:5]
job = cosa_job(dataset, scene, float(lam), "orbit_geo", "E071", overrides=[*fg.GD_OVERRIDES, "train.seed=0"],
               suffix="_rotsteps_gd6_seed0")
short = ["train.iterations=600", "train.offset_mask_prune_iterations=[400]"]
Path(out).mkdir(parents=True, exist_ok=True)
(Path(out) / "launch.json").write_text(json.dumps({          # what gsclab.launch would record (the A stage reads it)
    "exp": "E071", "name": f"_trial/{dataset}/{scene}", "module": job.module, "config": job.config,
    "overrides": [*job.overrides, *short, f"data.model_path={out}"], "tags": ["trial"], "job_type": "codec"}, indent=1))
for a in [job.module, job.config, *job.overrides, *short, f"data.model_path={out}"]:
    sys.stdout.write(a + "\0")
PY
}
anneal_args() {  # source out: the A stage's module, config and overrides for 20 iterations (NUL-separated)
    .venv/bin/python - "$@" <<'PY'
import json
import sys
from pathlib import Path
from gsclab.anneal_run import command
source, out = Path(sys.argv[1]), Path(sys.argv[2])
cmd = command(source, "E071", out, iterations=20)
module = cmd[cmd.index("--module") + 1]
args = [module, cmd[cmd.index("--config") + 1], *cmd[cmd.index("--") + 1:], f"data.model_path={out}"]
out.mkdir(parents=True, exist_ok=True)
warm = next(a for a in args if a.startswith("warm.module="))
(out / "launch.json").write_text(json.dumps({"module": module, "overrides": [warm]}))
for a in args:
    sys.stdout.write(a + "\0")
PY
}
run_capped() {  # gb log module config overrides...: a direct (unlogged) trial job in COSA's folder
    local gb=$1 log=$2
    shift 2
    (cd third_party/COSA-GS && PYTHONPATH="${ROOT}/src:$(pwd)" WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        ../../.venv/bin/python -m gsclab.capped --gpu-fraction "$(fraction "${gb}")" --threads 4 --report-peak "$@" < /dev/null) \
        > "${log}" 2>&1
    grep -aE "peak|Error|error" "${log}" | tail -3 | cut -c1-300
}
checks() {  # run dir: ledger, decode_check, shared parts
    local run=$1
    .venv/bin/python - "${run}" <<'PY' || return 1
import sys
from pathlib import Path
from gsclab.bitstream import components, ledger_for_run
run = Path(sys.argv[1])
parts = ledger_for_run(run, int_codec=False)
assert sum(components(parts).values()) == len((run / "scene.bin").read_bytes())
print(f"ledger OK: {run.name} {parts['total']} B")
PY
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${run}" < /dev/null || return 1
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 .venv/bin/python - "${run}" <<'PY' || return 1
import sys
from pathlib import Path
import torch
from gsclab.analysis import final_geo as fg
from gsclab.models import shared_prior
run = Path(sys.argv[1])
payload = shared_prior.load(str(fg.GD6))
state = torch.load(run / "checkpoints" / "final.pt", map_location="cpu", weights_only=False)["model_state"]
missing = [n for n in payload["names"] if n not in state]
changed = [n for n in payload["names"] if n in state and not torch.equal(state[n].cpu(), payload["state"][n].cpu())]
assert not missing and not changed, f"shared parts missing {missing[:3]} or changed {changed[:3]}"
print(f"shared check OK: {run.name}: {len(payload['names'])} shared tensors equal GD6's")
PY
}

echo "[$(date -u +%FT%T)] E071 trial starts"
declare -A GB30=([train]=6.0 [playroom]=6.0)
for spec in "tandt train 0.016" "deep_blending playroom 0.016"; do
    read -r dataset scene lam <<< "${spec}"
    out="${ROOT}/${TRIAL}/${scene}_gd"
    if [[ ! -f "${out}/results.json" ]]; then
        rm -rf "${out}"
        mapfile -d '' args < <(job_args "${dataset}" "${scene}" "${lam}" "${out}")
        [[ ${#args[@]} -gt 0 ]] || { echo "[$(date -u +%FT%T)] E071 trial: no job for ${scene}: stopping"; exit 1; }
        reserve "${GB30[$scene]}"
        echo "[$(date -u +%FT%T)] E071 trial ${scene} GD (600 iterations, full size, ${GB30[$scene]} GB)"
        run_capped "${GB30[$scene]}" "${TRIAL}/logs/${scene}_gd.log" "${args[@]}"
        release
    fi
    [[ -f "${out}/results.json" ]] || { echo "[$(date -u +%FT%T)] E071 trial: ${scene} GD failed: stopping"; exit 1; }
    checks "${out}" || { echo "[$(date -u +%FT%T)] E071 trial: ${scene} GD checks failed: stopping"; exit 1; }
done
src="${ROOT}/${TRIAL}/train_gd"
out="${ROOT}/${TRIAL}/train_gd_A20"
if [[ ! -f "${out}/results.json" ]]; then
    rm -rf "${out}"
    mapfile -d '' args < <(anneal_args "${src}" "${out}")
    [[ ${#args[@]} -gt 0 ]] || { echo "[$(date -u +%FT%T)] E071 trial: no A job: stopping"; exit 1; }
    reserve 7.0
    echo "[$(date -u +%FT%T)] E071 trial train GD A stage (20 iterations, full size, 7.0 GB)"
    run_capped 7.0 "${TRIAL}/logs/train_gd_A20.log" "${args[@]}"
    release
fi
[[ -f "${out}/results.json" ]] || { echo "[$(date -u +%FT%T)] E071 trial: the A stage failed: stopping"; exit 1; }
grep -aq "Adam: keep; learning rates x 0.01 over 20 iterations" "${TRIAL}/logs/train_gd_A20.log" \
    || { echo "[$(date -u +%FT%T)] E071 trial: the A stage did not report its anneal: stopping"; exit 1; }
checks "${out}" || { echo "[$(date -u +%FT%T)] E071 trial: A stage checks failed: stopping"; exit 1; }
for run in train_gd playroom_gd train_gd_A20; do
    cp "${TRIAL}/${run}/stdout.log" "${TRIAL}/logs/${run}.stdout.log" 2>/dev/null
    grep -a -o '"peak_memory_gib": [0-9.]*' "${TRIAL}/${run}/metrics.jsonl" 2>/dev/null | sort -t: -k2 -n | tail -1 \
        | sed "s/^/${run} /" >> "${TRIAL}/logs/peaks.txt"
    rm -rf "${TRIAL:?}/${run}"
done
date -u +%FT%T > "${MARK}"
echo "[$(date -u +%FT%T)] E071 trial passed (GD at full size on tandt/train, deep_blending/playroom and the A stage: ledger, decode_check, shared parts; peaks in ${TRIAL}/logs/peaks.txt)"
exit 0
