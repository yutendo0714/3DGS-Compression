#!/usr/bin/env bash
# E058's trial (docs/experiments/E058_quantised_networks.md), not used for any verdict. From O3's counter lambda 0.002
# seed-0 run, at 1/4 resolution, as gsclab.anneal_run builds E058's jobs (gsclab.models.cosa_orbit_qnet), run directly
# without W&B:
#   QN16 K0: K = 0 with Adam kept: must reproduce the source's scene.bin bit for bit (16 bits is O3's coding);
#   QN8 K0, QN4 K0: the source's state coded with 8- and 4-bit networks: the ledger's networks smaller, the ledger and
#        decode checks passing;
#   QN8 A20, QN4 A20: K = 20 annealed to 1/100: the anneal reported, the ledger and decode checks passing.
# Writes outputs/E058/_trial/checked when it passes. Run by the queue, or by hand as a short probe (gsclab.gpuroom
# then checks only the budget):
#   TRIAL_GB=4.5 scripts/train/trial_E058.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e058_trial.json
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
TRIAL=outputs/E058/_trial
SOURCE=outputs/E023/mipnerf360/counter/orbit_lmb0.002_rotsteps_seed0
MODULE=gsclab.models.cosa_orbit_qnet
warm() {  # bits name iterations anneal
    local bits=$1 name=$2 out="${ROOT}/${TRIAL}/QN$1_$2"
    [[ -f "${out}/results.json" ]] && return 0
    rm -rf "${out}"
    local args=()
    mapfile -d '' args < <(.venv/bin/python - "${ROOT}/${SOURCE}" "${out}" "$3" "$4" "${bits}" "${MODULE}" <<'PY'
import sys
from pathlib import Path
from gsclab.anneal_run import command
source, out, k, r, bits, module = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5], sys.argv[6]
cmd = command(source, "E058", out, iterations=k, anneal=r, extra=(f"model.network_bits={bits}", "data.resolution=4"),
              module=module, suffix=f"_qnet{bits}")
for a in [cmd[cmd.index("--config") + 1], *cmd[cmd.index("--") + 1:], f"data.model_path={out}"]:
    sys.stdout.write(a + "\0")
PY
)
    [[ ${#args[@]} -gt 0 ]] || { echo "E058 trial: no job for QN${bits}"; return 1; }
    mkdir -p "${ROOT}/${TRIAL}/logs"
    (cd third_party/COSA-GS && PYTHONPATH="${ROOT}/src:$(pwd)" WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        ../../.venv/bin/python -m gsclab.capped --gpu-fraction "$(fraction "${TRIAL_GB}")" --threads 4 --report-peak \
        gsclab.models.warmstart "${args[@]}" < /dev/null) \
        2>&1 | tee "${ROOT}/${TRIAL}/logs/QN${bits}_${name}.log" | grep -aE "peak|warmstart|Error|error" | cut -c1-300
    [[ -d "${out}" ]] && echo "{\"module\": \"gsclab.models.warmstart\", \"overrides\": [\"warm.module=${MODULE}\"]}" > "${out}/launch.json"
    [[ -f "${out}/results.json" ]] && cp "${ROOT}/${TRIAL}/logs/QN${bits}_${name}.log" "${out}/trial.log"
    return 0
}
ledger_check() {  # run dir, source dir, "smaller" or "same": the ledger sums; the networks' bytes against the source's
    .venv/bin/python - "$1" "$2" "$3" <<'PY'
import json
import sys
from pathlib import Path
from gsclab.bitstream import components, ledger_for_run
run, source, want = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
parts = ledger_for_run(run, int_codec=False)
assert sum(components(parts).values()) == len((run / "scene.bin").read_bytes())
src = json.loads((source / "ledger.json").read_text())
nets, src_nets = parts["entropy_model"] + parts["render_mlp"], src["entropy_model"] + src["render_mlp"]
assert (nets < 0.6 * src_nets) if want == "smaller" else (nets == src_nets), (nets, src_nets)
print(f"ledger OK: {run.name} {parts['total']} B (networks {nets} B; the source's {src_nets} B)")
PY
}
[[ -f "${TRIAL}/checked" ]] && exit 0
reserve "${TRIAL_GB}"
echo "[$(date -u +%FT%T)] E058 trial starts"
warm 16 K0 0 1
for bits in 8 4; do
    warm "${bits}" K0 0 1
    warm "${bits}" A20 20 0.01
done
release
fail() { echo "[$(date -u +%FT%T)] E058 trial: $1: stopping"; exit 1; }
for name in QN16_K0 QN8_K0 QN4_K0 QN8_A20 QN4_A20; do
    [[ -f "${TRIAL}/${name}/results.json" ]] || fail "${name} failed"
done
cmp -s "${TRIAL}/QN16_K0/scene.bin" "${SOURCE}/scene.bin" || fail "QN16 K0 is not the source's bitstream"
echo "QN16 K0 reproduces the source's scene.bin bit for bit"
ledger_check "${TRIAL}/QN16_K0" "${SOURCE}" same || fail "QN16 K0 ledger"
for name in QN8_K0 QN4_K0 QN8_A20 QN4_A20; do
    ledger_check "${TRIAL}/${name}" "${SOURCE}" smaller || fail "${name} ledger"
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${TRIAL}/${name}" || fail "${name} decode_check"
done
for name in QN8_A20 QN4_A20; do
    grep -q "Adam: keep; learning rates x 0.01 over 20 iterations" "${TRIAL}/logs/${name}.log" || fail "${name} did not report the anneal"
done
date -u +%FT%T > "${TRIAL}/checked"
echo "[$(date -u +%FT%T)] E058 trial passed (16 bits reproduces O3's bitstream; 8 and 4 bits: smaller networks, ledger and decode checks; the anneal reported)"
