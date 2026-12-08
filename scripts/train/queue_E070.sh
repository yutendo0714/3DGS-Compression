#!/usr/bin/env bash
# E070 (docs/experiments/E070_aligned_transfer.md): does the shared render MLP (E035's S128 + the scene's FiLM) align
# the coordinates so that E055's heads transfer? New lambda-0.002 runs, codec seed 0:
#   1. A-S128F learnt again with train.seed=1 (gsclab.models.scaffold_film, E042's stage A otherwise), 3 scenes;
#   2. SBF (gsclab.models.cosa_shared_film) from it, 3 runs;
#   3. O0 (official float COSA) from E055's official stage learnt again with train.seed=1, 3 runs;
#   4. once E042's stage B has its three lambda-0.002 runs: the probe (gsclab.probes.transfer_aligned, S2U S2S S3U S3S)
#      and the note's tables (gsclab.analysis.transfer_aligned);
#   5. only if G70 does not hold (the note's rule): SBF with codec seed 1 from E042's A-S128F (3 runs), then S1S.
#   scripts/train/tmux_run.sh e070 scripts/train/queue_E070.sh
# One job at a time beside the other queues: each waits for room (gsclab.gpuroom, checked twice 30 s apart), reserves
# it in logs/gpu_reservations/e070.json and is capped with GSCLAB_GPU_FRACTION. Resumable (finished steps skipped).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION="$(pwd)/logs/gpu_reservations/e070.json"   # absolute: the probe step runs from COSA's folder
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
S128=${ROOT}/outputs/E035/shared/s128/shared_mlp.pt
FILM=("model.shared_mlp=${S128}" model.shared_film=true)
[[ -f "${S128}" ]] || { echo "[$(date -u +%FT%T)] E070: no shared set ${S128}: stopping"; exit 1; }
SCENES=(counter kitchen bonsai)
# E042's stage-B estimates for these scenes (the float codec); a run that stops without results is tried once more
# with 1.5 GB more.
declare -A GB=([counter]=7.8 [kitchen]=9.0 [bonsai]=9.6)
declare -A RETRY_GB=([counter]=9.3 [kitchen]=10.5 [bonsai]=11.1)

codec() {  # label out scene [gsclab.jobs cosa args...]: one codec run with its retry and decode check
    local label=$1 out=$2 scene=$3
    shift 2
    for gb in "${GB[$scene]}" "${RETRY_GB[$scene]}"; do
        [[ -f "${out}/results.json" ]] && break
        if [[ -d "${out}" ]]; then            # a run that stopped part way: keep its log, start it again
            mkdir -p logs/failed_runs/E070
            cp "${out}/stdout.log" "logs/failed_runs/E070/$(basename "$(dirname "${out}")")_$(basename "${out}")_$(date -u +%H%M%S).log" 2>/dev/null
            rm -rf "${out}"
        fi
        reserve "${gb}"
        echo "[$(date -u +%FT%T)] E070 ${label} ${scene} starts (reserved ${gb} GB)"
        GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.jobs cosa --dataset mipnerf360 --scenes "${scene}" \
            --exp E070 "${@:2}"
        release
    done
    [[ -f "${out}/results.json" ]] || { echo "[$(date -u +%FT%T)] E070 ${label} ${scene} failed twice: stopping"; exit 1; }
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}" \
        || { echo "[$(date -u +%FT%T)] E070 ${label} ${scene}: decode_check failed: stopping"; exit 1; }
    echo "[$(date -u +%FT%T)] E070 ${label} ${scene} done"
}

probe() {  # settings...: the probe with a 1.5 GB reservation, then the note's tables
    reserve 1.5
    echo "[$(date -u +%FT%T)] E070 probe $* starts (reserved 1.5 GB)"
    cd third_party/COSA-GS                     # COSA's modules read their configs from here
    PYTHONPATH="${ROOT}/src:$(pwd)" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        ../../.venv/bin/python -m gsclab.capped --gpu-fraction 0.06 --threads 4 gsclab.probes.transfer_aligned \
        --settings "$@" 2>&1 | grep --line-buffered -v -i "warning\|laspy\|detach()\|return float"
    local status=${PIPESTATUS[0]}           # the probe's own exit (grep's is 1 when every line is filtered)
    cd "${ROOT}"
    release
    [[ ${status} -eq 0 ]] || { echo "[$(date -u +%FT%T)] E070 probe $* failed (exit ${status}): stopping"; exit 1; }
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.transfer_aligned
    echo "[$(date -u +%FT%T)] E070 probe $* done"
}

# ---------------------------------------------------------------- 1. A-S128F learnt again with train.seed=1
for scene in "${SCENES[@]}"; do
    out=outputs/E070/scaffold15k_s128f_seed1/mipnerf360/${scene}
    [[ -f "${out}/results.json" ]] && continue
    reserve 6.0
    echo "[$(date -u +%FT%T)] E070 A-S128F seed 1 ${scene} starts (reserved 6.0 GB)"
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 GSCLAB_GPU_FRACTION=$(fraction 6.0) .venv/bin/python -m gsclab.jobs scaffold \
        --dataset mipnerf360 --scenes "${scene}" --exp E070 --scaffold s128f_sg1
    release
    [[ -f "${out}/results.json" ]] || { echo "[$(date -u +%FT%T)] E070 A-S128F seed 1 ${scene} failed: stopping"; exit 1; }
    echo "[$(date -u +%FT%T)] E070 A-S128F seed 1 ${scene} done"
done

# ---------------------------------------------------------------- 2. SBF from it; 3. O0 from E055's seed-1 stage
for scene in "${SCENES[@]}"; do
    codec "SBF stage seed 1" "outputs/E070/mipnerf360/${scene}/shared_film_lmb0.002_s128f_sg1_seed0" "${scene}" \
        --variant shared_film --scaffold s128f_sg1 --lambdas 0.002 --suffix _s128f_sg1_seed0 --overrides "${FILM[@]}" train.seed=0
done
for scene in "${SCENES[@]}"; do
    codec "O0 stage seed 1" "outputs/E070/mipnerf360/${scene}/float_lmb0.002_sg1_seed0" "${scene}" \
        --variant float --scaffold official_sg1 --lambdas 0.002 --suffix _sg1_seed0 --overrides train.seed=0
done

# ---------------------------------------------------------------- 4. the probe, once E042's lambda-0.002 runs exist
waiting=0
until all=1; for scene in "${SCENES[@]}"; do
        [[ -f "outputs/E042/mipnerf360/${scene}/shared_film_lmb0.002_s128f_seed0/results.json" ]] || all=0
    done; [[ ${all} -eq 1 ]]; do
    [[ ${waiting} -eq 0 ]] && echo "[$(date -u +%FT%T)] E070 waits for E042's three lambda-0.002 runs"
    waiting=1
    sleep 600
done
probe S2U S2S S3U S3S

# ---------------------------------------------------------------- 5. S1S, only if G70 does not hold
if CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.transfer_aligned --needs-s1s; then
    echo "[$(date -u +%FT%T)] E070: G70 does not hold: S1S's runs (codec seed 1) start (pre-registered)"
    for scene in "${SCENES[@]}"; do
        codec "SBF codec seed 1" "outputs/E070/mipnerf360/${scene}/shared_film_lmb0.002_s128f_seed1" "${scene}" \
            --variant shared_film --scaffold s128f --lambdas 0.002 --suffix _s128f_seed1 --overrides "${FILM[@]}" train.seed=1
    done
    probe S1S
fi
echo "[$(date -u +%FT%T)] E070 queue done"
