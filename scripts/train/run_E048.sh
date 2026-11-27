# E048 (docs/experiments/E048_dict_prior_adapted.md): E041's dictionary block shared, frozen and unsent beside COSA's
# entropy model trained and sent per scene from the pretraining's values (gsclab.models.cosa_dict_prior, Orbit-L).
# Sourced by the queue scripts of its two parts, each with its own steps and its own turn in configs/gpu_order.txt:
#   scripts/train/queue_E048a.sh   the trial; AD: from E041's PD6 (the dictionary kept), its 18 runs
#   scripts/train/queue_E048b.sh   A: from E045's P6 (no dictionary), its 18 runs, once the trial has passed
# The development runs: lambda 0.002, 0.008, 0.0006 on counter, kitchen, bonsai, seed 0 then seed 1. Part b claims
# nothing on the GPU until the trial has passed (gsclab.gpuroom --idle). One job at a time beside the other queues
# (gsclab.gpuroom, checked twice 30 s apart; reserved in logs/gpu_reservations/<queue>.json; capped with
# GSCLAB_GPU_FRACTION); a job that stops without results is tried once more with more memory. Resumable.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
QUEUE=$(basename "$0" .sh)
QUEUE=${QUEUE#queue_}
QUEUE=${QUEUE,,}                                    # e048a, e048b: the name gsclab.gpuroom finds
[[ ${QUEUE} =~ ^e048[ab]$ ]] || { echo "run_E048.sh: sourced by ${0}, not by a queue_E048<part>.sh"; exit 1; }
(( ${#STEPS[@]} )) || { echo "${QUEUE}: no steps"; exit 1; }
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/${QUEUE}.json
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
trap 'rm -f "${RESERVATION}"' EXIT
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
reserve() {
    until room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
idle() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --idle > /dev/null; }
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
analyse() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.dict_prior > /dev/null; }
TAG=${QUEUE^^}
TAG=${TAG/E048/E048 part }
ROOT=$(pwd)
PD6=${ROOT}/outputs/E041/pretrain/pd6/shared_prior.pt
P6=${ROOT}/outputs/E045/pretrain/p6/shared_prior.pt
declare -A SUFFIX=([AD]=_ol_ad6 [A]=_ol_a6)
# as PD's runs (O3's estimate plus 1 GB), then 1.5 GB more
declare -A GB=([counter]=7.8 [kitchen]=9.0 [bonsai]=9.6)
declare -A RETRY_GB=([counter]=9.3 [kitchen]=10.5 [bonsai]=11.1)

arm_overrides() {  # arm: the model's overrides
    case $1 in
        AD) echo "model.orbit_linear=true model.dict_entries=128 model.dict_dim=32 model.dict_hidden=64 model.shared_prior=${PD6}" ;;
        A) echo "model.orbit_linear=true model.dict_entries=0 model.shared_prior=${P6}" ;;
    esac
}

probe() {  # run dir: the dictionary's use (gsclab.probes.dict_usage, descriptive), under its own 1.5 GB reservation
    local run
    run=$(realpath "$1")
    [[ -f "${run}/dict_usage.json" ]] && return 0
    reserve 1.5
    (cd third_party/COSA-GS && PYTHONPATH="${ROOT}/src:$(pwd)" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        ../../.venv/bin/python -m gsclab.capped --gpu-fraction "$(fraction 1.5)" --threads 4 gsclab.probes.dict_usage \
        "${run}") || echo "[$(date -u +%FT%T)] ${TAG}: dict_usage failed (${run})"
    release
}

trial() {
    [[ -f outputs/E048/_trial/checked ]] && return 0
    bash scripts/train/trial_E048.sh || { echo "[$(date -u +%FT%T)] ${TAG}: the trial failed: stopping"; exit 1; }
}

wait_trial() {
    local told=""
    until [[ -f outputs/E048/_trial/checked ]]; do
        [[ -z ${told} ]] && echo "[$(date -u +%FT%T)] ${TAG} waits for the trial (part a)"
        told=1
        idle
        sleep 600
    done
}

runs() {  # arm: its 18 development runs, seed 0 then 1
    local arm=$1 seed lam scene suffix out gb
    local -a overrides
    read -r -a overrides <<< "$(arm_overrides "${arm}")"
    for seed in 0 1; do
        for lam in 0.002 0.008 0.0006; do
            for scene in counter kitchen bonsai; do
                suffix=${SUFFIX[$arm]}_seed${seed}
                out=outputs/E048/mipnerf360/${scene}/dict_prior_lmb${lam}${suffix}
                for gb in "${GB[$scene]}" "${RETRY_GB[$scene]}"; do
                    [[ -f "${out}/results.json" ]] && break
                    if [[ -d "${out}" ]]; then        # a run that stopped part way: keep its log, start it again
                        mkdir -p logs/failed_runs/E048
                        cp "${out}/stdout.log" "logs/failed_runs/E048/${arm}_${scene}_lmb${lam}_seed${seed}_$(date -u +%H%M%S).log" 2>/dev/null
                        rm -rf "${out}"
                    fi
                    reserve "${gb}"
                    echo "[$(date -u +%FT%T)] ${TAG} ${arm} ${scene} lambda ${lam} seed ${seed} starts (reserved ${gb} GB)"
                    GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.jobs cosa --dataset mipnerf360 \
                        --scenes "${scene}" --exp E048 --variant dict_prior --lambdas "${lam}" --suffix "${suffix}" \
                        --overrides "${overrides[@]}" "train.seed=${seed}"
                    release
                done
                if [[ -f "${out}/results.json" ]]; then
                    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}"
                    [[ ${arm} == AD ]] && probe "${out}"
                fi
                analyse
            done
        done
    done
    echo "[$(date -u +%FT%T)] ${TAG} ${arm} done"
}

for step in "${STEPS[@]}"; do
    case ${step} in
        trial) trial ;;
        wait_trial) wait_trial ;;
        runs:*) runs "${step#runs:}" ;;
        *) echo "${QUEUE}: unknown step ${step}"; exit 1 ;;
    esac
done
echo "[$(date -u +%FT%T)] ${TAG} queue done"
