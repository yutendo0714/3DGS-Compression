# E051 (docs/experiments/E051_pretrain_seed.md): E047's shared geometric block learnt again with pretraining seed 1,
# for H47's replication and the size of the difference between two pretrainings. Sourced by the queue scripts of its
# two parts, each with its own steps and its own turn in configs/gpu_order.txt:
#   scripts/train/queue_E051a.sh   the trial; GDb: GD's block learnt with seed 1 (gd6b), GDb's 18 runs, then the
#                                  dictionary's use of the pretraining's six scenes and of the 18 runs
#   scripts/train/queue_E051b.sh   GMb: GM's encoder learnt with seed 1 (gm6b) and GMb's 18 runs
# The blocks are learnt as E047's (gsclab.models.cosa_geo_pretrain: E041's six DL3DV scenes and their official
# Scaffold-GS 15K, the same lambda per scene, 30K), with train.seed=1 instead of 0. The development runs
# (gsclab.models.cosa_orbit_geo on Orbit-T, as E047's GD and GM): lambda 0.002, 0.008, 0.0006 on counter, kitchen,
# bonsai, codec seed 0 then 1. Part b starts once the trial has passed and claims nothing on the GPU until then
# (gsclab.gpuroom --idle). One job at a time beside the other queues (gsclab.gpuroom, checked twice 30 s apart;
# reserved in logs/gpu_reservations/<queue>.json; capped with GSCLAB_GPU_FRACTION); a job that stops without results
# is tried once more with more memory. Resumable. The 1.5 GB dict_usage probes run after all of part a's runs, not
# between them: a probe's grant would become the queue's claim between two runs and let a queue ranked after it in
# (the gap E047's part a left open seven times, docs/research_log/2026-11-29_geo_context_verdict.md).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
QUEUE=$(basename "$0" .sh)
QUEUE=${QUEUE#queue_}
QUEUE=${QUEUE,,}                                    # e051a, e051b: the name gsclab.gpuroom finds
[[ ${QUEUE} =~ ^e051[ab]$ ]] || { echo "run_E051.sh: sourced by ${0}, not by a queue_E051<part>.sh"; exit 1; }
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
analyse() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.pretrain_seed > /dev/null; }
list() { local IFS=,; echo "[$*]"; }
TAG=${QUEUE^^}
TAG=${TAG/E051/E051 part }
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
PRETRAIN_SEED=1
PRETRAIN_DIR=${ROOT}/outputs/E051/pretrain
declare -A BLOCK=([GMb]=gm6b [GDb]=gd6b)                                       # the arm's shared block
declare -A SUFFIX=([GMb]=_rotsteps_gm6b [GDb]=_rotsteps_gd6b)
# as E047's runs (O3's estimate plus 1 GB), then 1.5 GB more
declare -A GB=([counter]=7.8 [kitchen]=9.0 [bonsai]=9.6)
declare -A RETRY_GB=([counter]=9.3 [kitchen]=10.5 [bonsai]=11.1)

arm_overrides() {  # arm: the model's overrides
    case $1 in
        GMb) echo "${O3[*]} ${GEO[*]} model.shared_prior=${PRETRAIN_DIR}/gm6b/shared_prior.pt" ;;
        GDb) echo "${O3[*]} ${GEO[*]} ${DICT[*]} model.shared_prior=${PRETRAIN_DIR}/gd6b/shared_prior.pt" ;;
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
    [[ -f outputs/E051/_trial/checked ]] && return 0
    bash scripts/train/trial_E051.sh || { echo "[$(date -u +%FT%T)] ${TAG}: the trial failed: stopping"; exit 1; }
}

wait_trial() {
    local told=""
    until [[ -f outputs/E051/_trial/checked ]]; do
        [[ -z ${told} ]] && echo "[$(date -u +%FT%T)] ${TAG} waits for the trial (part a)"
        told=1
        idle
        sleep 600
    done
}

pretrain() {  # block (gd6b | gm6b): learn the shared block on the six DL3DV scenes with the pretraining seed
    local block=$1 out=${PRETRAIN_DIR}/$1 gb scene
    local -a model sources=() scaffolds=()
    case ${block} in
        gd6b) model=("${O3[@]}" "${GEO[@]}" "${DICT[@]}") ;;
        gm6b) model=("${O3[@]}" "${GEO[@]}") ;;
    esac
    for scene in "${SCENES[@]}"; do
        sources+=("${DL3DV}/${scene}")
        scaffolds+=("${ROOT}/outputs/E041/scaffold15k/dl3dv/${scene:0:16}/point_cloud/iteration_15000")
        [[ -f "${scaffolds[-1]}/extra_params.pt" ]] || { echo "[$(date -u +%FT%T)] ${TAG}: no Scaffold-GS ${scaffolds[-1]}: stopping"; exit 1; }
    done
    for gb in 7.0 9.0; do      # E047's pretrainings peaked at 4.33 (GM6) and 5.20 GiB (GD6) allocated
        [[ -f "${out}/shared_prior.pt" && -f "${out}/results.json" ]] && break
        if [[ -d "${out}" ]]; then            # a pretraining that stopped part way: keep its log, start it again
            mkdir -p logs/failed_runs/E051
            cp "${out}/stdout.log" "logs/failed_runs/E051/pretrain_${block}_$(date -u +%H%M%S).log" 2>/dev/null
            rm -rf "${out}"
        fi
        reserve "${gb}"
        echo "[$(date -u +%FT%T)] ${TAG} pretrain/${block} starts (reserved ${gb} GB)"
        OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.launch \
            --exp E051 --name "pretrain/${block}" --module gsclab.models.cosa_geo_pretrain --output "${out}" \
            --config config/codec30k_mipnerf360.yaml --job-type pretrain --tags "e051,geo-context,pretrain,${block}" \
            --no-ledger -- "${model[@]}" model.physical_voxel_size=0.0 "train.seed=${PRETRAIN_SEED}" \
            "pretrain.sources=$(list "${sources[@]}")" "pretrain.scaffolds=$(list "${scaffolds[@]}")" \
            "pretrain.lambdas=$(list "${LAMBDAS[@]}")" || echo "[$(date -u +%FT%T)] ${TAG} pretrain/${block} failed"
        release
    done
    [[ -f "${out}/shared_prior.pt" ]] || { echo "[$(date -u +%FT%T)] ${TAG} pretrain/${block} failed: stopping"; exit 1; }
    for scene in "${SCENES[@]}"; do
        run="${out}/scenes/${scene:0:16}"
        ledger_check "${run}" && CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${run}"
    done
    analyse
    echo "[$(date -u +%FT%T)] ${TAG} pretrain/${block} done"
}

runs() {  # arm: its 18 development runs, codec seed 0 then 1
    local arm=$1 seed lam scene suffix out gb
    local -a overrides
    read -r -a overrides <<< "$(arm_overrides "${arm}")"
    [[ -f "${PRETRAIN_DIR}/${BLOCK[$arm]}/shared_prior.pt" ]] || { echo "[$(date -u +%FT%T)] ${TAG}: no ${BLOCK[$arm]}: stopping"; exit 1; }
    for seed in 0 1; do
        for lam in 0.002 0.008 0.0006; do
            for scene in counter kitchen bonsai; do
                suffix=${SUFFIX[$arm]}_seed${seed}
                out=outputs/E051/mipnerf360/${scene}/orbit_geo_lmb${lam}${suffix}
                for gb in "${GB[$scene]}" "${RETRY_GB[$scene]}"; do
                    [[ -f "${out}/results.json" ]] && break
                    if [[ -d "${out}" ]]; then        # a run that stopped part way: keep its log, start it again
                        mkdir -p logs/failed_runs/E051
                        cp "${out}/stdout.log" "logs/failed_runs/E051/${arm}_${scene}_lmb${lam}_seed${seed}_$(date -u +%H%M%S).log" 2>/dev/null
                        rm -rf "${out}"
                    fi
                    reserve "${gb}"
                    echo "[$(date -u +%FT%T)] ${TAG} ${arm} ${scene} lambda ${lam} seed ${seed} starts (reserved ${gb} GB)"
                    GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.jobs cosa --dataset mipnerf360 \
                        --scenes "${scene}" --exp E051 --variant orbit_geo --lambdas "${lam}" --suffix "${suffix}" \
                        --overrides "${overrides[@]}" "train.seed=${seed}"
                    release
                done
                [[ -f "${out}/results.json" ]] && CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}"
                analyse
            done
        done
    done
    echo "[$(date -u +%FT%T)] ${TAG} ${arm} done"
}

probes() {  # arm (GDb): the dictionary's use of its pretraining's six scenes and of its 18 runs, after all the runs
    local arm=$1 seed lam scene
    for scene in "${SCENES[@]}"; do
        probe "${PRETRAIN_DIR}/${BLOCK[$arm]}/scenes/${scene:0:16}"
    done
    for seed in 0 1; do
        for lam in 0.002 0.008 0.0006; do
            for scene in counter kitchen bonsai; do
                out=outputs/E051/mipnerf360/${scene}/orbit_geo_lmb${lam}${SUFFIX[$arm]}_seed${seed}
                [[ -f "${out}/results.json" ]] && probe "${out}"
            done
        done
    done
    analyse
    echo "[$(date -u +%FT%T)] ${TAG} ${arm} probes done"
}

for step in "${STEPS[@]}"; do
    case ${step} in
        trial) trial ;;
        wait_trial) wait_trial ;;
        pretrain:*) pretrain "${step#pretrain:}" ;;
        runs:*) runs "${step#runs:}" ;;
        probes:*) probes "${step#probes:}" ;;
        *) echo "${QUEUE}: unknown step ${step}"; exit 1 ;;
    esac
done
echo "[$(date -u +%FT%T)] ${TAG} queue done"
