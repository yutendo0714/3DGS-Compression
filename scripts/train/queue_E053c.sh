#!/usr/bin/env bash
# E053 part c (docs/experiments/E053_anneal_all_arms.md): E051's GDb and GMb (the GD and GM forms, the shared block
# learned at seed 1), continued with the same A stage as parts a and b (gsclab.anneal_run: 2,500 iterations, every
# learning rate annealed to 1/100, Adam kept, the source's seed, no intermediate evaluation): GDb, then GMb; inside an
# arm, lambda 0.002, 0.008, 0.0006 x counter, kitchen, bonsai x seed 0, 1 (gsclab.analysis.anneal_all --jobs).
# No trial: the arms' module, cosa_orbit_geo, is the one part a's trial covered (GDN, G) and part a ran GD and GM on.
# After each run, its shared, unsent parts must equal the source's shared block (GD6b or GM6b; the trial's check);
# the queue stops if they do not. One job at a time beside the other queues (gsclab.gpuroom, checked twice 30 s apart;
# reserved in logs/gpu_reservations/e053c.json; capped with GSCLAB_GPU_FRACTION at O3's shares, as GD and GM ran);
# a job that stops without results is tried once more with 1.5 GB more. Resumable.
#   scripts/train/tmux_run.sh e053c scripts/train/queue_E053c.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e053c.json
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
analyse() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.anneal_all > /dev/null < /dev/null || true; }
shared_check() {  # run dir, source dir: the shared, unsent parts equal the shared file's values
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 .venv/bin/python - "$1" "$2" <<'PY'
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
declare -A GB=([counter]=7.8 [kitchen]=9.0 [bonsai]=9.6)               # O3's shares, as GD and GM ran (part a)
declare -A RETRY_GB=([counter]=9.3 [kitchen]=10.5 [bonsai]=11.1)
ARMS=(GDb GMb)

for arm in "${ARMS[@]}"; do
    n=0
    mapfile -t JOBLIST < <(.venv/bin/python -m gsclab.analysis.anneal_all --jobs --arms "${arm}")
    for job in "${JOBLIST[@]}"; do
        read -r _ scene lam seed src out <<< "${job}"
        for gb in "${GB[$scene]}" "${RETRY_GB[$scene]}"; do
            [[ -f "${out}/results.json" ]] && break
            if [[ -d "${out}" ]]; then        # a run that stopped part way: keep its log, start it again
                mkdir -p logs/failed_runs/E053
                cp "${out}/stdout.log" "logs/failed_runs/E053/$(basename "${out}")_$(date -u +%H%M%S).log" 2>/dev/null
                rm -rf "${out}"
            fi
            reserve "${gb}"
            echo "[$(date -u +%FT%T)] E053 ${arm} ${scene} lambda ${lam} seed ${seed} starts (reserved ${gb} GB)"
            GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.anneal_run "${src}" --exp E053 \
                --output "${out}" < /dev/null
            release
        done
        if [[ -f "${out}/results.json" ]]; then
            CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}" < /dev/null
            shared_check "${out}" "${src}" < /dev/null \
                || { echo "[$(date -u +%FT%T)] E053 ${arm} ${scene} lambda ${lam} seed ${seed}: the shared check failed: stopping"; exit 1; }
            n=$((n + 1))
        else
            echo "[$(date -u +%FT%T)] E053 ${arm} ${scene} lambda ${lam} seed ${seed} failed twice: skipped"
        fi
        analyse
    done
    echo "[$(date -u +%FT%T)] E053 ${arm} done (${n} runs)"
done
analyse
echo "[$(date -u +%FT%T)] E053 part c queue done"
