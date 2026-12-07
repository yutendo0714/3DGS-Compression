#!/usr/bin/env bash
# E053's trial (docs/experiments/E053_anneal_all_arms.md), not used for any verdict. For each training module the arms
# use (scaffold_codec.train for O0, cosa_orbit_dict for OD, cosa_shared_prior for PD, cosa_orbit_geo for GDN and G),
# from the arm's counter lambda 0.002 seed-0 run, at 1/4 resolution (gsclab.anneal_run's job, run directly without
# W&B):
#   K0:  K = 0 with Adam kept (warm.optimizer=keep): must reproduce the source's scene.bin bit for bit;
#   A20: K = 20 annealed to 1/100 (warm.anneal=0.01): must report the anneal, pass the ledger and decode checks, and
#        keep the shared, unsent parts at the shared file's values (PD, GDN).
# Writes outputs/E053/_trial/checked when it passes. Run by the queue, or by hand as a short probe (gsclab.gpuroom
# then checks only the budget):
#   TRIAL_GB=4.5 scripts/train/trial_E053.sh
# Part b (scripts/train/queue_E053b.sh) names the arms whose module the trial above did not cover; the same checks
# then write outputs/E053/_trial/checked_<arms joined by _>:
#   scripts/train/trial_E053.sh OS OSD      # cosa_orbit_slices, without and with the per-scene dictionary
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e053_trial.json
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
trap 'rm -f "${RESERVATION}"' EXIT
TRIAL_GB=${TRIAL_GB:-4.5}
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
reserve() {
    until room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
ROOT=$(pwd)
TRIAL=outputs/E053/_trial
declare -A SOURCES=(
    [O0]=outputs/E023/mipnerf360/counter/float_lmb0.002_seed0
    [OD]=outputs/E033/mipnerf360/counter/orbit_dict_lmb0.002_rotsteps_d64_seed0
    [PD]=outputs/E041/mipnerf360/counter/shared_prior_lmb0.002_ol_d128_pd6_seed0
    [GDN]=outputs/E049/mipnerf360/counter/orbit_geo_lmb0.002_rotsteps_gdn6_seed0
    [G]=outputs/E047/mipnerf360/counter/orbit_geo_lmb0.002_rotsteps_g32_seed0
    [OS]=outputs/E037/mipnerf360/counter/orbit_slices_lmb0.002_rotsteps_s4_seed0
    [OSD]=outputs/E037/mipnerf360/counter/orbit_slices_lmb0.002_rotsteps_s4_d64_seed0
)
if [[ $# -gt 0 ]]; then
    ARMS=("$@")
    MARK="${TRIAL}/checked_$(IFS=_; echo "$*")"
else
    ARMS=(O0 OD PD GDN G)
    MARK="${TRIAL}/checked"
fi
for arm in "${ARMS[@]}"; do
    [[ -n ${SOURCES[$arm]:-} ]] || { echo "E053 trial: no source for ${arm}"; exit 1; }
done
warm() {  # arm name iterations anneal: the arm's source continued as gsclab.anneal_run builds it
    local arm=$1 name=$2 out="${ROOT}/${TRIAL}/$1_$2"
    [[ -f "${out}/results.json" ]] && return 0
    rm -rf "${out}"
    local args=()
    mapfile -d '' args < <(.venv/bin/python - "${ROOT}/${SOURCES[$arm]}" "${out}" "$3" "$4" <<'PY'
import sys
from pathlib import Path
from gsclab.anneal_run import command
source, out, k, r = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
cmd = command(source, "E053", out, iterations=k, anneal=r, extra=("data.resolution=4",))
for a in [cmd[cmd.index("--config") + 1], *cmd[cmd.index("--") + 1:], f"data.model_path={out}"]:
    sys.stdout.write(a + "\0")
PY
)
    [[ ${#args[@]} -gt 0 ]] || { echo "E053 trial: no job for ${arm}"; return 1; }
    mkdir -p "${ROOT}/${TRIAL}/logs"
    (cd third_party/COSA-GS && PYTHONPATH="${ROOT}/src:$(pwd)" WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        ../../.venv/bin/python -m gsclab.capped --gpu-fraction "$(fraction "${TRIAL_GB}")" --threads 4 --report-peak \
        gsclab.models.warmstart "${args[@]}" < /dev/null) \
        2>&1 | tee "${ROOT}/${TRIAL}/logs/${arm}_${name}.log" | grep -aE "peak|warmstart|Error|error" | cut -c1-300
    local module
    module=$(.venv/bin/python -c "import json, sys; print(json.load(open(sys.argv[1]))['module'])" "${ROOT}/${SOURCES[$arm]}/launch.json")
    [[ -d "${out}" ]] && echo "{\"module\": \"gsclab.models.warmstart\", \"overrides\": [\"warm.module=${module}\"]}" > "${out}/launch.json"
    [[ -f "${out}/results.json" ]] && cp "${ROOT}/${TRIAL}/logs/${arm}_${name}.log" "${out}/trial.log"
    return 0
}
ledger_check() {  # run dir
    .venv/bin/python - "$1" <<'PY'
import sys
from pathlib import Path
from gsclab.bitstream import components, ledger_for_run
run = Path(sys.argv[1])
parts = ledger_for_run(run, int_codec=False)
assert sum(components(parts).values()) == len((run / "scene.bin").read_bytes())
print(f"ledger OK: {run.name} {parts['total']} B (entropy model {parts['entropy_model']} B)")
PY
}
shared_check() {  # run dir, source dir: the shared, unsent parts equal the shared file's values
    CUDA_VISIBLE_DEVICES= .venv/bin/python - "$1" "$2" <<'PY'
import json
import sys
from pathlib import Path
import torch
from gsclab.models import shared_prior
run, source = Path(sys.argv[1]), Path(sys.argv[2])
path = next(o.split("=", 1)[1] for o in json.loads((source / "launch.json").read_text())["overrides"]
            if o.startswith("model.shared_prior="))
payload = shared_prior.load(path)
state = torch.load(run / "checkpoints" / "final.pt", map_location="cpu", weights_only=False)["model_state"]
missing = [n for n in payload["names"] if n not in state]
changed = [n for n in payload["names"] if n in state and not torch.equal(state[n].cpu(), payload["state"][n].cpu())]
assert not missing and not changed, f"shared parts missing {missing[:3]} or changed {changed[:3]}"
print(f"shared check OK: {run.name}: {len(payload['names'])} shared tensors equal {Path(path).parent.name}'s")
PY
}
[[ -f "${MARK}" ]] && exit 0
reserve "${TRIAL_GB}"
echo "[$(date -u +%FT%T)] E053 trial starts (${ARMS[*]})"
for arm in "${ARMS[@]}"; do
    warm "${arm}" K0 0 1
    warm "${arm}" A20 20 0.01
done
release
for arm in "${ARMS[@]}"; do
    src="${SOURCES[$arm]}"
    for name in K0 A20; do
        [[ -f "${TRIAL}/${arm}_${name}/results.json" ]] \
            || { echo "[$(date -u +%FT%T)] E053 trial: ${arm} ${name} failed: stopping"; exit 1; }
    done
    cmp -s "${TRIAL}/${arm}_K0/scene.bin" "${src}/scene.bin" \
        || { echo "[$(date -u +%FT%T)] E053 trial: ${arm} K0 (K = 0, Adam kept) is not the source's bitstream: stopping"; exit 1; }
    echo "${arm}: K0 reproduces the source's scene.bin bit for bit"
    grep -q "Adam: keep; learning rates x 0.01 over 20 iterations" "${TRIAL}/logs/${arm}_A20.log" \
        || { echo "[$(date -u +%FT%T)] E053 trial: ${arm} A20 did not report the anneal: stopping"; exit 1; }
    ledger_check "${TRIAL}/${arm}_A20" || { echo "[$(date -u +%FT%T)] E053 trial: ${arm} A20 ledger check failed: stopping"; exit 1; }
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${TRIAL}/${arm}_A20" \
        || { echo "[$(date -u +%FT%T)] E053 trial: ${arm} A20 decode_check failed: stopping"; exit 1; }
    if [[ ${arm} == PD || ${arm} == GDN ]]; then
        shared_check "${TRIAL}/${arm}_A20" "${src}" || { echo "[$(date -u +%FT%T)] E053 trial: ${arm} shared parts changed: stopping"; exit 1; }
    fi
done
date -u +%FT%T > "${MARK}"
if [[ $# -gt 0 ]]; then
    echo "[$(date -u +%FT%T)] E053 trial passed (K = 0 with Adam kept bit for bit for ${ARMS[*]}; the anneal reported; ledger and decode checks)"
else
    echo "[$(date -u +%FT%T)] E053 trial passed (K = 0 with Adam kept bit for bit for O0, OD, PD, GDN, G; the anneal reported; ledger and decode checks; PD's and GDN's shared parts unchanged)"
fi
exit 0
