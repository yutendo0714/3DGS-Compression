#!/usr/bin/env bash
# E052 (docs/experiments/E052_end_of_training.md): O3's 18 development runs (E023 seed 0, E039 seed 1) continued 2,500
# iterations from their checkpoints/final.pt with Adam's state (gsclab.models.warmstart, warm.optimizer=keep), as
#   C   at the final learning rates, view-order seed = the source's, evaluated every 250 iterations;
#   A   with every learning rate annealed to 1/100 over the 2,500 (warm.anneal=0.01), same seed, evaluated every 250;
#   C'  as C with the view-order seed + 10, no intermediate evaluation;
#   A'  as A with the view-order seed + 10, no intermediate evaluation.
# Sources in the order lambda 0.002, 0.008, 0.0006 x counter, kitchen, bonsai x seed 0, 1; C, A, C', A' for each.
# The trial first (scripts/train/trial_E052.sh, unless it has passed by hand). One job at a time beside the other
# queues (gsclab.gpuroom, checked twice 30 s apart; reserved in logs/gpu_reservations/e052.json; capped with
# GSCLAB_GPU_FRACTION at O3's shares); a job that stops without results is tried once more with 1.5 GB more.
# Resumable.
#   scripts/train/tmux_run.sh e052 scripts/train/queue_E052.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e052.json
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
analyse() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.end_of_training > /dev/null; }
K=2500
O3=(model.orbit_rotation=true model.orbit_channel_steps=true)
declare -A GB=([counter]=7.8 [kitchen]=9.0 [bonsai]=9.6)               # O3's shares (E039)
declare -A RETRY_GB=([counter]=9.3 [kitchen]=10.5 [bonsai]=11.1)
declare -A SUFFIX=([C]=_c [A]=_a [Cc]=_c10 [Ac]=_a10)                    # Cc, Ac: C', A'
declare -A ANNEAL=([C]=1 [A]=0.01 [Cc]=1 [Ac]=0.01)
declare -A CAMERA=([C]=0 [A]=0 [Cc]=10 [Ac]=10)                         # added to the source's seed
declare -A EVALS=([C]=250 [A]=250 [Cc]=0 [Ac]=0)
source_dir() {  # scene lambda seed: O3's run (gsclab.analysis.two_seeds' folders)
    if [[ $3 == 0 ]]; then echo "outputs/E023/mipnerf360/$1/orbit_lmb$2_rotsteps_seed0"
    else echo "outputs/E039/mipnerf360/$1/orbit_lmb$2_rotsteps_seed1"; fi
}

if [[ ! -f outputs/E052/_trial/checked ]]; then
    bash scripts/train/trial_E052.sh || { echo "[$(date -u +%FT%T)] E052: the trial failed: stopping"; exit 1; }
fi
for seed in 0 1; do
    for lam in 0.002 0.008 0.0006; do
        for scene in counter kitchen bonsai; do
            src=$(source_dir "${scene}" "${lam}" "${seed}")
            [[ -f "${src}/checkpoints/final.pt" ]] || { echo "[$(date -u +%FT%T)] E052: no ${src}/checkpoints/final.pt: stopping"; exit 1; }
            for v in C A Cc Ac; do
                suffix=${SUFFIX[$v]}_src${seed}
                out=outputs/E052/mipnerf360/${scene}/warm_lmb${lam}${suffix}
                for gb in "${GB[$scene]}" "${RETRY_GB[$scene]}"; do
                    [[ -f "${out}/results.json" ]] && break
                    if [[ -d "${out}" ]]; then        # a run that stopped part way: keep its log, start it again
                        mkdir -p logs/failed_runs/E052
                        cp "${out}/stdout.log" "logs/failed_runs/E052/${scene}_lmb${lam}${suffix}_$(date -u +%H%M%S).log" 2>/dev/null
                        rm -rf "${out}"
                    fi
                    reserve "${gb}"
                    echo "[$(date -u +%FT%T)] E052 ${v} ${scene} lambda ${lam} source seed ${seed} starts (reserved ${gb} GB)"
                    GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.jobs cosa --dataset mipnerf360 \
                        --scenes "${scene}" --exp E052 --variant warm --lambdas "${lam}" --suffix "${suffix}" \
                        --overrides warm.module=gsclab.models.cosa_orbit "warm.source=${src}" "warm.iterations=${K}" \
                        warm.optimizer=keep "warm.anneal=${ANNEAL[$v]}" "warm.eval_interval=${EVALS[$v]}" \
                        "train.seed=$(( seed + ${CAMERA[$v]} ))" "${O3[@]}"
                    release
                done
                [[ -f "${out}/results.json" ]] && CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}"
                analyse
            done
            echo "[$(date -u +%FT%T)] E052 ${scene} lambda ${lam} source seed ${seed} done"
        done
    done
done
analyse
echo "[$(date -u +%FT%T)] E052 queue done"
