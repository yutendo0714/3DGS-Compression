# E047 (docs/experiments/E047_geo_context.md): the decoded anchors' neighbourhood as the context's common-space
# query, with an external dictionary of typical local structures. Sourced by the queue scripts of its two parts,
# each with its own steps and its own turn in configs/gpu_order.txt:
#   scripts/train/queue_E047a.sh   the trial; GD: the shared block with the dictionary (gd6) and GD's 18 runs
#   scripts/train/queue_E047b.sh   GM: the shared encoder (gm6) and GM's 18 runs; then G's 18 runs
# The shared blocks are learnt as E041's prior was (gsclab.models.cosa_geo_pretrain: E041's six DL3DV scenes and
# their official Scaffold-GS 15K, the same lambda per scene, 30K, seed 0), each scene on Orbit-T with its own COSA
# entropy model and its own projection. The development runs (gsclab.models.cosa_orbit_geo on Orbit-T): lambda
# 0.002, 0.008, 0.0006 on counter, kitchen, bonsai, seed 0 then seed 1. Part b starts once the trial has passed and
# claims nothing on the GPU until then (gsclab.gpuroom --idle). One job at a time beside the other queues
# (gsclab.gpuroom, checked twice 30 s apart; reserved in logs/gpu_reservations/<queue>.json; capped with
# GSCLAB_GPU_FRACTION); a job that stops without results is tried once more with more memory. Resumable.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
QUEUE=$(basename "$0" .sh)
QUEUE=${QUEUE#queue_}
QUEUE=${QUEUE,,}                                    # e047a, e047b: the name gsclab.gpuroom finds
[[ ${QUEUE} =~ ^e047[ab]$ ]] || { echo "run_E047.sh: sourced by ${0}, not by a queue_E047<part>.sh"; exit 1; }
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
analyse() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.geo_context > /dev/null; }
list() { local IFS=,; echo "[$*]"; }
TAG=${QUEUE^^}
TAG=${TAG/E047/E047 part }
ROOT=$(pwd)
DL3DV=/datasets/DL3DV
SCENES=(074b65972001df859504b51561de914b800856c49debd41ded904ed1b2e196bd
        43975facb299a5806ef8dff56bef08a7992c23fc6246aff203e1894b8c56a334
        6fbb0354e2b939279dfe3e25a1d94217e9daa94da7377efeb0a39ded1dfe27ad
        9689fea83d4cb285a0c58c9fa4fab8d6bc7c24ccd304b40a1f6dd894856ea1fe
        a9b62a7796b03c591b1cf55f4dcd7b26e39853eb4ab9c1ea7143785a269feeee
        bc292846ddda1896ed49dca9adb6d12b997a84846b53e4b4d13d150dbd4ae123)      # E041's six scenes, same order
LAMBDAS=(0.0006 0.002 0.008 0.0006 0.002 0.008)                                # E041's lambda per scene
O3=(model.orbit_rotation=true model.orbit_channel_steps=true)
GEO=(model.geo_width=32 model.geo_scales=5)
DICT=(model.geo_dict_entries=128 model.geo_dict_dim=32 model.geo_dict_hidden=64)
PRETRAIN_DIR=${ROOT}/outputs/E047/pretrain
declare -A BLOCK=([GM]=gm6 [GD]=gd6)                                           # the arm's shared block
declare -A SUFFIX=([G]=_rotsteps_g32 [GM]=_rotsteps_gm6 [GD]=_rotsteps_gd6)
# O3's estimate plus 1 GB (as every arm's seed 0 in the theme), then 1.5 GB more
declare -A GB=([counter]=7.8 [kitchen]=9.0 [bonsai]=9.6)
declare -A RETRY_GB=([counter]=9.3 [kitchen]=10.5 [bonsai]=11.1)

arm_overrides() {  # arm: the model's overrides
    case $1 in
        G) echo "${O3[*]} ${GEO[*]}" ;;
        GM) echo "${O3[*]} ${GEO[*]} model.shared_prior=${PRETRAIN_DIR}/gm6/shared_prior.pt" ;;
        GD) echo "${O3[*]} ${GEO[*]} ${DICT[*]} model.shared_prior=${PRETRAIN_DIR}/gd6/shared_prior.pt" ;;
    esac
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
    [[ -f outputs/E047/_trial/checked ]] && return 0
    bash scripts/train/trial_E047.sh || { echo "[$(date -u +%FT%T)] ${TAG}: the trial failed: stopping"; exit 1; }
}

wait_trial() {
    local told=""
    until [[ -f outputs/E047/_trial/checked ]]; do
        [[ -z ${told} ]] && echo "[$(date -u +%FT%T)] ${TAG} waits for the trial (part a)"
        told=1
        idle
        sleep 600
    done
}

pretrain() {  # block (gd6 | gm6): learn the shared block on the six DL3DV scenes
    local block=$1 out=${PRETRAIN_DIR}/$1 gb scene
    local -a model sources=() scaffolds=()
    case ${block} in
        gd6) model=("${O3[@]}" "${GEO[@]}" "${DICT[@]}") ;;
        gm6) model=("${O3[@]}" "${GEO[@]}") ;;
    esac
    for scene in "${SCENES[@]}"; do
        sources+=("${DL3DV}/${scene}")
        scaffolds+=("${ROOT}/outputs/E041/scaffold15k/dl3dv/${scene:0:16}/point_cloud/iteration_15000")
        [[ -f "${scaffolds[-1]}/extra_params.pt" ]] || { echo "[$(date -u +%FT%T)] ${TAG}: no Scaffold-GS ${scaffolds[-1]}: stopping"; exit 1; }
    done
    for gb in 7.0 9.0; do      # E041's pretraining peaked at 4.9 GiB allocated (six scenes)
        [[ -f "${out}/shared_prior.pt" && -f "${out}/results.json" ]] && break
        rm -rf "${out}"
        reserve "${gb}"
        echo "[$(date -u +%FT%T)] ${TAG} pretrain/${block} starts (reserved ${gb} GB)"
        OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.launch \
            --exp E047 --name "pretrain/${block}" --module gsclab.models.cosa_geo_pretrain --output "${out}" \
            --config config/codec30k_mipnerf360.yaml --job-type pretrain --tags "e047,geo-context,pretrain,${block}" \
            --no-ledger -- "${model[@]}" model.physical_voxel_size=0.0 train.seed=0 \
            "pretrain.sources=$(list "${sources[@]}")" "pretrain.scaffolds=$(list "${scaffolds[@]}")" \
            "pretrain.lambdas=$(list "${LAMBDAS[@]}")" || echo "[$(date -u +%FT%T)] ${TAG} pretrain/${block} failed"
        release
    done
    [[ -f "${out}/shared_prior.pt" ]] || { echo "[$(date -u +%FT%T)] ${TAG} pretrain/${block} failed: stopping"; exit 1; }
    for scene in "${SCENES[@]}"; do
        run="${out}/scenes/${scene:0:16}"
        ledger_check "${run}" && CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${run}"
        [[ ${block} == gd6 ]] && probe "${run}"
    done
    analyse
    echo "[$(date -u +%FT%T)] ${TAG} pretrain/${block} done"
}

runs() {  # arm: its 18 development runs, seed 0 then 1
    local arm=$1 seed lam scene suffix out gb
    local -a overrides
    read -r -a overrides <<< "$(arm_overrides "${arm}")"
    for seed in 0 1; do
        for lam in 0.002 0.008 0.0006; do
            for scene in counter kitchen bonsai; do
                suffix=${SUFFIX[$arm]}_seed${seed}
                out=outputs/E047/mipnerf360/${scene}/orbit_geo_lmb${lam}${suffix}
                for gb in "${GB[$scene]}" "${RETRY_GB[$scene]}"; do
                    [[ -f "${out}/results.json" ]] && break
                    if [[ -d "${out}" ]]; then        # a run that stopped part way: keep its log, start it again
                        mkdir -p logs/failed_runs/E047
                        cp "${out}/stdout.log" "logs/failed_runs/E047/${arm}_${scene}_lmb${lam}_seed${seed}_$(date -u +%H%M%S).log" 2>/dev/null
                        rm -rf "${out}"
                    fi
                    reserve "${gb}"
                    echo "[$(date -u +%FT%T)] ${TAG} ${arm} ${scene} lambda ${lam} seed ${seed} starts (reserved ${gb} GB)"
                    GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.jobs cosa --dataset mipnerf360 \
                        --scenes "${scene}" --exp E047 --variant orbit_geo --lambdas "${lam}" --suffix "${suffix}" \
                        --overrides "${overrides[@]}" "train.seed=${seed}"
                    release
                done
                if [[ -f "${out}/results.json" ]]; then
                    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}"
                    [[ ${arm} == GD ]] && probe "${out}"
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
        pretrain:*) pretrain "${step#pretrain:}" ;;
        runs:*) runs "${step#runs:}" ;;
        *) echo "${QUEUE}: unknown step ${step}"; exit 1 ;;
    esac
done
echo "[$(date -u +%FT%T)] ${TAG} queue done"
