# E046 (docs/experiments/E046_more_scenes.md): E041's shared prior with the dictionary (PD) and E045's without it (P)
# learnt on 24 DL3DV scenes instead of six. Sourced by the queue scripts of its two parts, each with its own steps
# and its own turn in configs/gpu_order.txt:
#   scripts/train/queue_E046a.sh   the trial; the 18 new scenes' official Scaffold-GS 15K; PD24's pretraining and its
#                                  18 runs
#   scripts/train/queue_E046b.sh   once PD24's pretraining is done (one 24-scene pretraining at a time: memory):
#                                  P24's pretraining and its 18 runs
# The new scenes (gsclab.dl3dv): DL3DV's scenes outside E035's eight in a fixed drawn order; a scene whose Scaffold-GS
# 15K fails twice (6.0 GB, then 9.0 GB) or has more than 400,000 anchors is skipped, until 18 are taken
# (outputs/E046/scenes.json). The pretraining: gsclab.models.cosa_prior_pretrain as E041's (30K, seed 0), on E041's
# six scenes and the 18 (lambdas 0.0006, 0.002, 0.008 in turn). The development runs (gsclab.models.cosa_shared_prior,
# Orbit-L): lambda 0.002, 0.008, 0.0006 on counter, kitchen, bonsai, seed 0 then seed 1. One job at a time beside
# the other queues (gsclab.gpuroom, checked twice 30 s apart; reserved in logs/gpu_reservations/<queue>.json; capped
# with GSCLAB_GPU_FRACTION); a pretraining also waits for 24 GB of free RAM. A job that stops without results is tried
# again with more memory. Resumable.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
QUEUE=$(basename "$0" .sh)
QUEUE=${QUEUE#queue_}
QUEUE=${QUEUE,,}                                    # e046a, e046b: the name gsclab.gpuroom finds
[[ ${QUEUE} =~ ^e046[ab]$ ]] || { echo "run_E046.sh: sourced by ${0}, not by a queue_E046<part>.sh"; exit 1; }
(( ${#STEPS[@]} )) || { echo "${QUEUE}: no steps"; exit 1; }
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/${QUEUE}.json
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
trap 'rm -f "${RESERVATION}"' EXIT
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
ram() { awk -v need="$1" '/^MemAvailable:/ { exit !($2 / 1048576 >= need) }' /proc/meminfo; }   # GiB free
reserve() {  # gb [ram GiB]: wait for room on the GPU (and for free RAM), then reserve it
    until { [[ -z ${2:-} ]] || ram "$2"; } && room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
idle() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --idle > /dev/null; }
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
analyse() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.more_scenes > /dev/null; }
dl3dv() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.dl3dv "$@"; }
TAG=${QUEUE^^}
TAG=${TAG/E046/E046 part }
ROOT=$(pwd)
DL3DV=/datasets/DL3DV
STAGES=${ROOT}/outputs/E046/scaffold15k/dl3dv
SCENES_JSON=${ROOT}/outputs/E046/scenes.json
NEW_SCENES=18
PD=(model.orbit_linear=true model.dict_entries=128 model.dict_dim=32 model.dict_hidden=64)    # E041's PD
P=(model.orbit_linear=true model.dict_entries=0)                                              # E045's P
PRETRAIN_DIR=${ROOT}/outputs/E046/pretrain
PRETRAIN_RAM=24              # GiB free before a 24-scene pretraining starts (about 15 GiB measured at 2-3 scenes)
declare -A BLOCK=([PD24]=pd24 [P24]=p24)                                     # the arm's shared prior
declare -A SUFFIX=([PD24]=_ol_d128_pd24 [P24]=_ol_p24)
# O3's estimate plus 1 GB (as every arm's seed 0 in the theme), then 1.5 GB more
declare -A GB=([counter]=7.8 [kitchen]=9.0 [bonsai]=9.6)
declare -A RETRY_GB=([counter]=9.3 [kitchen]=10.5 [bonsai]=11.1)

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

launch() {  # gb name module output [launch args...]: one logged job (gsclab.launch) under its reservation
    local gb=$1 name=$2 module=$3 output=$4
    shift 4
    echo "[$(date -u +%FT%T)] ${TAG} ${name} starts (reserved ${gb} GB)"
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.launch \
        --exp E046 --name "${name}" --module "${module}" --output "${output}" "$@" \
        || echo "[$(date -u +%FT%T)] ${TAG} ${name} failed"
}

trial() {
    [[ -f outputs/E046/_trial/checked ]] && return 0
    bash scripts/train/trial_E046.sh || { echo "[$(date -u +%FT%T)] ${TAG}: the trial failed: stopping"; exit 1; }
}

scenes() {  # the 18 new scenes' official Scaffold-GS 15K, in the drawn order, then outputs/E046/scenes.json
    local scene out gb
    [[ -f ${SCENES_JSON} ]] && return 0
    while scene=$(dl3dv next "${STAGES}" "${NEW_SCENES}") && [[ -n ${scene} ]]; do
        out=${STAGES}/${scene:0:16}
        for gb in 6.0 9.0; do                # E041's Scaffold-GS stages took 6.0 GB
            [[ -f "${out}/point_cloud/iteration_15000/extra_params.pt" ]] && break
            if [[ -d "${out}" ]]; then        # a stage that stopped part way: keep its log, start it again
                mkdir -p logs/failed_runs/E046
                cp "${out}/stdout.log" "logs/failed_runs/E046/scaffold_${scene:0:16}_$(date -u +%H%M%S).log" 2>/dev/null
                rm -rf "${out}"
            fi
            reserve "${gb}"
            launch "${gb}" "dl3dv/${scene:0:16}/scaffold15k" gsclab.models.scaffold_shared "${out}" \
                --config config/scaffold15k_mipnerf360.yaml --job-type scaffold --tags "e046,dl3dv,scaffold" --no-ledger -- \
                "data.root=${DL3DV}" "data.scene=${scene}" data.data_device=cpu model.physical_voxel_size=0.0
            release
        done
        if [[ ! -f "${out}/point_cloud/iteration_15000/extra_params.pt" ]]; then
            mkdir -p "${out}" && date -u +%FT%T > "${out}/failed"
            echo "[$(date -u +%FT%T)] ${TAG}: no Scaffold-GS 15K for ${scene:0:16}: skipped"
        fi
    done
    dl3dv write "${STAGES}" "${NEW_SCENES}" "${SCENES_JSON}" || { echo "[$(date -u +%FT%T)] ${TAG}: no scenes.json: stopping"; exit 1; }
    analyse
    echo "[$(date -u +%FT%T)] ${TAG} scenes done"
}

wait_pretrain() {  # block: wait, claiming nothing on the GPU, until that pretraining has finished
    local out=${PRETRAIN_DIR}/$1 told=""
    until [[ -f "${out}/shared_prior.pt" && -f "${out}/results.json" ]]; do
        [[ -z ${told} ]] && echo "[$(date -u +%FT%T)] ${TAG} waits for pretrain/$1 (part a)"
        told=1
        idle
        sleep 600
    done
}

pretrain() {  # block (pd24 | p24): learn the shared prior on the 24 DL3DV scenes
    local block=$1 out=${PRETRAIN_DIR}/$1 gb run sources scaffolds lambdas
    local -a model
    case ${block} in
        pd24) model=("${PD[@]}") ;;
        p24) model=("${P[@]}") ;;
    esac
    [[ -f ${SCENES_JSON} ]] || { echo "[$(date -u +%FT%T)] ${TAG}: no ${SCENES_JSON}: stopping"; exit 1; }
    sources=$(dl3dv field "${SCENES_JSON}" sources)
    scaffolds=$(dl3dv field "${SCENES_JSON}" scaffolds)
    lambdas=$(dl3dv field "${SCENES_JSON}" lambdas)
    for gb in 12.0 15.0 18.0; do     # about 5.8 GB of scene state (4.3 M anchors) and E041's 3.5 GB of one step
        [[ -f "${out}/shared_prior.pt" && -f "${out}/results.json" ]] && break
        if [[ -d "${out}" ]]; then
            mkdir -p logs/failed_runs/E046
            cp "${out}/stdout.log" "logs/failed_runs/E046/pretrain_${block}_$(date -u +%H%M%S).log" 2>/dev/null
            rm -rf "${out}"
        fi
        reserve "${gb}" "${PRETRAIN_RAM}"
        launch "${gb}" "pretrain/${block}" gsclab.models.cosa_prior_pretrain "${out}" \
            --config config/codec30k_mipnerf360.yaml --job-type pretrain --tags "e046,shared-prior,pretrain,${block}" \
            --no-ledger -- "${model[@]}" model.physical_voxel_size=0.0 train.seed=0 \
            "pretrain.sources=${sources}" "pretrain.scaffolds=${scaffolds}" "pretrain.lambdas=${lambdas}"
        release
    done
    [[ -f "${out}/shared_prior.pt" ]] || { echo "[$(date -u +%FT%T)] ${TAG} pretrain/${block} failed: stopping"; exit 1; }
    for run in "${out}"/scenes/*/; do
        run=${run%/}
        ledger_check "${run}" && CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${run}"
        [[ ${block} == pd24 ]] && probe "${run}"
    done
    analyse
    echo "[$(date -u +%FT%T)] ${TAG} pretrain/${block} done"
}

runs() {  # arm (PD24 | P24): its 18 development runs, seed 0 then 1
    local arm=$1 seed lam scene suffix out gb
    local prior=${PRETRAIN_DIR}/${BLOCK[$arm]}/shared_prior.pt
    local -a overrides
    case ${arm} in
        PD24) overrides=("${PD[@]}") ;;
        P24) overrides=("${P[@]}") ;;
    esac
    [[ -f ${prior} ]] || { echo "[$(date -u +%FT%T)] ${TAG}: no ${prior}: stopping"; exit 1; }
    for seed in 0 1; do
        for lam in 0.002 0.008 0.0006; do
            for scene in counter kitchen bonsai; do
                suffix=${SUFFIX[$arm]}_seed${seed}
                out=outputs/E046/mipnerf360/${scene}/shared_prior_lmb${lam}${suffix}
                for gb in "${GB[$scene]}" "${RETRY_GB[$scene]}"; do
                    [[ -f "${out}/results.json" ]] && break
                    if [[ -d "${out}" ]]; then        # a run that stopped part way: keep its log, start it again
                        mkdir -p logs/failed_runs/E046
                        cp "${out}/stdout.log" "logs/failed_runs/E046/${arm}_${scene}_lmb${lam}_seed${seed}_$(date -u +%H%M%S).log" 2>/dev/null
                        rm -rf "${out}"
                    fi
                    reserve "${gb}"
                    echo "[$(date -u +%FT%T)] ${TAG} ${arm} ${scene} lambda ${lam} seed ${seed} starts (reserved ${gb} GB)"
                    GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.jobs cosa --dataset mipnerf360 \
                        --scenes "${scene}" --exp E046 --variant shared_prior --lambdas "${lam}" --suffix "${suffix}" \
                        --overrides "${overrides[@]}" "model.shared_prior=${prior}" "train.seed=${seed}"
                    release
                done
                if [[ -f "${out}/results.json" ]]; then
                    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}"
                    [[ ${arm} == PD24 ]] && probe "${out}"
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
        scenes) scenes ;;
        wait_pretrain:*) wait_pretrain "${step#wait_pretrain:}" ;;
        pretrain:*) pretrain "${step#pretrain:}" ;;
        runs:*) runs "${step#runs:}" ;;
        *) echo "${QUEUE}: unknown step ${step}"; exit 1 ;;
    esac
done
echo "[$(date -u +%FT%T)] ${TAG} queue done"
