#!/usr/bin/env bash
# E071 (docs/experiments/E071_final_eval_geo.md): the final evaluation of the theme's line on COSA, in its turn of
# configs/gpu_order.txt (after E070). The trial first (scripts/train/trial_E071.sh, unless it has passed); then, in
# passes of growing GPU share (up to 9.5 GB, up to 13.5 GB, then the rest), each pass:
#   1. the A stage (gsclab.anneal_run: 2,500 iterations, every learning rate annealed to 1/100, Adam kept, the source's
#      seed) of the finished 30k runs without one (gsclab.analysis.final_geo --jobs anneal --max-gb <pass>): the
#      existing O3 runs, then the new ones;
#   2. the new 30,000-iteration runs (gsclab.analysis.final_geo --jobs train --max-gb <pass>): GD on every point
#      (gsclab.jobs cosa --variant orbit_geo with E047's GD flags and block GD6, train.seed=<s>) and O3's seed 1 of
#      bicycle, flowers, stump, treehill, train, truck (as E023 and E039: --variant orbit, train.seed=1);
#   3. the A stage of those new runs.
# Each list comes smallest GPU share first. The passes (12-11 21:00) let the queue go on with the smaller scenes
# while E069's two queues hold 8 GB (a gap for bicycle's 16.5 GB opens only after them). One job at a time beside the
# other queues (gsclab.gpuroom, checked twice 30 s apart; reserved in logs/gpu_reservations/e071.json; capped with
# GSCLAB_GPU_FRACTION at the job's share); a job that stops without results is tried once more with 1.5 GB more.
# Every finished run gets decode_check, kept in the run as decode_check.txt, and every GD run (30k and A) the
# shared-parts check (GD6's values), kept as shared_check.txt. Resumable.
#   scripts/train/tmux_run.sh e071 scripts/train/queue_E071.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e071.json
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
plus() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.1f", a + b }'; }
analyse() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.final_geo > /dev/null < /dev/null || true; }
checked() {  # run dir arm: decode_check (and, for GD, the shared-parts check), kept in the run
    { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "$1" < /dev/null; echo "exit=$?"; } > "$1/decode_check.txt" 2>&1
    head -1 "$1/decode_check.txt" | cut -c1-300
    [[ $2 == GD ]] || return 0
    { CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 .venv/bin/python - "$1" <<'PY'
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
      echo "exit=$?"; } > "$1/shared_check.txt" 2>&1
    head -1 "$1/shared_check.txt" | cut -c1-300
}
keep_failed() {  # run dir: a run that stopped part way: keep its log, remove it
    mkdir -p logs/failed_runs/E071
    cp "$1/stdout.log" "logs/failed_runs/E071/$(basename "$(dirname "$1")")_$(basename "$1")_$(date -u +%H%M%S).log" 2>/dev/null
    rm -rf "$1"
}

anneal_all() {  # max GB
    local job dataset scene arm lam seed gb src out
    mapfile -t JOBLIST < <(.venv/bin/python -m gsclab.analysis.final_geo --jobs anneal --max-gb "$1")
    for job in "${JOBLIST[@]}"; do
        read -r dataset scene arm lam seed gb src out <<< "${job}"
        for need in "${gb}" "$(plus "${gb}" 1.5)"; do
            [[ -f "${out}/results.json" ]] && break
            [[ -d "${out}" ]] && keep_failed "${out}"
            reserve "${need}"
            echo "[$(date -u +%FT%T)] E071 A ${arm} ${dataset}/${scene} lambda ${lam} seed ${seed} starts (reserved ${need} GB)"
            GSCLAB_GPU_FRACTION=$(fraction "${need}") .venv/bin/python -m gsclab.anneal_run "${src}" --exp E071 \
                --output "${out}" < /dev/null
            release
        done
        if [[ -f "${out}/results.json" ]]; then
            checked "${out}" "${arm}"
            echo "[$(date -u +%FT%T)] E071 A ${arm} ${dataset}/${scene} lambda ${lam} seed ${seed} done"
        else
            echo "[$(date -u +%FT%T)] E071 A ${arm} ${dataset}/${scene} lambda ${lam} seed ${seed} failed twice: skipped"
        fi
        analyse
    done
}

if [[ ! -f outputs/E071/_trial/checked ]]; then
    bash scripts/train/trial_E071.sh < /dev/null || { echo "[$(date -u +%FT%T)] E071: the trial failed: stopping"; exit 1; }
fi
mapfile -t GD_FLAGS < <(.venv/bin/python -c "from gsclab.analysis import final_geo as fg; print('\n'.join(fg.GD_OVERRIDES))")
[[ ${#GD_FLAGS[@]} -eq 8 ]] || { echo "[$(date -u +%FT%T)] E071: GD's overrides not read: stopping"; exit 1; }
train_all() {  # max GB
    local job dataset scene arm lam seed gb out need
    local -a variant
    mapfile -t TRAINLIST < <(.venv/bin/python -m gsclab.analysis.final_geo --jobs train --max-gb "$1")
    for job in "${TRAINLIST[@]}"; do
        read -r dataset scene arm lam seed gb out <<< "${job}"
        if [[ ${arm} == GD ]]; then
            variant=(--variant orbit_geo --suffix "_rotsteps_gd6_seed${seed}" --overrides "${GD_FLAGS[@]}" "train.seed=${seed}")
        else
            variant=(--variant orbit --suffix "_rotsteps_seed${seed}" --overrides model.orbit_rotation=true \
                     model.orbit_channel_steps=true "train.seed=${seed}")
        fi
        for need in "${gb}" "$(plus "${gb}" 1.5)"; do
            [[ -f "${out}/results.json" ]] && break
            [[ -d "${out}" ]] && keep_failed "${out}"
            reserve "${need}"
            echo "[$(date -u +%FT%T)] E071 30k ${arm} ${dataset}/${scene} lambda ${lam} seed ${seed} starts (reserved ${need} GB)"
            GSCLAB_GPU_FRACTION=$(fraction "${need}") .venv/bin/python -m gsclab.jobs cosa --dataset "${dataset}" \
                --scenes "${scene}" --exp E071 --lambdas "${lam}" "${variant[@]}" < /dev/null
            release
        done
        if [[ -f "${out}/results.json" ]]; then
            checked "${out}" "${arm}"
            echo "[$(date -u +%FT%T)] E071 30k ${arm} ${dataset}/${scene} lambda ${lam} seed ${seed} done"
        else
            echo "[$(date -u +%FT%T)] E071 30k ${arm} ${dataset}/${scene} lambda ${lam} seed ${seed} failed twice: skipped"
        fi
        analyse
    done
}

for pass in 9.5 13.5 99; do
    echo "[$(date -u +%FT%T)] E071 pass up to ${pass} GB starts"
    anneal_all "${pass}"
    train_all "${pass}"
    anneal_all "${pass}"
done
analyse
echo "[$(date -u +%FT%T)] E071 queue done"
