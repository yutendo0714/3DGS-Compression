# E043 (docs/experiments/E043_two_seeds.md): seed 1 of the theme's development arms. Sourced by the queue scripts
# of its three parts, each with the arms of its part in order and its own turn in configs/gpu_order.txt:
#   scripts/train/queue_E043a.sh   the axis (the external dictionary):    PD
#   scripts/train/queue_E043b.sh   the foundation (form 3):               O0 SB SBF
#   scripts/train/queue_E043c.sh   the per-scene dictionaries:            OD OS OSD
# An arm starts once its nine seed-0 runs are finished (in its own experiment's queue). Each seed-1 run is its seed-0
# run's job again with train.seed=1 and nothing else changed (gsclab.reseed, from the seed-0 run's launch.json),
# under outputs/E043. While the next arm waits for its seed 0, the queue claims nothing on the GPU
# (gsclab.gpuroom --idle). One job at a time beside the other queues (gsclab.gpuroom, checked twice 30 s apart;
# reserved in logs/gpu_reservations/<queue>.json; capped with GSCLAB_GPU_FRACTION); a job that stops without
# results is tried once more with 1.5 GB more. Resumable (finished runs are skipped).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
QUEUE=$(basename "$0" .sh)
QUEUE=${QUEUE#queue_}
QUEUE=${QUEUE,,}                                    # e043a, e043b, e043c: the name gsclab.gpuroom finds
[[ ${QUEUE} =~ ^e043[abc]$ ]] || { echo "seed1_E043.sh: sourced by ${0}, not by a queue_E043<part>.sh"; exit 1; }
(( ${#ARMS[@]} )) || { echo "${QUEUE}: no arms"; exit 1; }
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
seeds() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.two_seeds "$@"; }
TAG=${QUEUE^^}
TAG=${TAG/E043/E043 part }
# O3's estimate plus 1 GB (the same first try as every arm's seed 0), then 1.5 GB more
declare -A GB=([counter]=7.8 [kitchen]=9.0 [bonsai]=9.6)
declare -A RETRY_GB=([counter]=9.3 [kitchen]=10.5 [bonsai]=11.1)

run_arm() {  # arm: its nine seed-1 runs
    local arm=$1 i scene source out gb
    local -a sources outs
    mapfile -t sources < <(seeds --runs "${arm}" 0)
    mapfile -t outs < <(seeds --runs "${arm}" 1)
    (( ${#sources[@]} == 9 && ${#outs[@]} == 9 )) || { echo "[$(date -u +%FT%T)] ${TAG} ${arm}: no run list"; return 1; }
    for i in "${!sources[@]}"; do
        source=${sources[$i]}
        out=${outs[$i]}
        scene=$(basename "$(dirname "${out}")")
        for gb in "${GB[$scene]}" "${RETRY_GB[$scene]}"; do
            [[ -f "${out}/results.json" ]] && break
            if [[ -d "${out}" ]]; then        # a run that stopped part way: keep its log, start it again
                mkdir -p logs/failed_runs/E043
                cp "${out}/stdout.log" "logs/failed_runs/E043/$(basename "${out}")_${scene}_$(date -u +%H%M%S).log" 2>/dev/null
                rm -rf "${out}"
            fi
            reserve "${gb}"
            echo "[$(date -u +%FT%T)] ${TAG} ${arm} seed 1 $(basename "${out}") ${scene} starts (reserved ${gb} GB)"
            GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.reseed "${source}" --seed 1 --exp E043 \
                --output "${out}" || echo "[$(date -u +%FT%T)] ${TAG} ${arm} ${scene} $(basename "${out}") failed"
            release
        done
        [[ -f "${out}/results.json" ]] && CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}"
        seeds > /dev/null
    done
}

declare -A TRIED=()
told=""
while true; do
    next="" waiting=""
    for arm in "${ARMS[@]}"; do
        [[ -n ${TRIED[$arm]:-} ]] && continue
        if [[ $(seeds --count "${arm}" 0) == 9 ]]; then next=${arm}; break; fi
        waiting="${waiting} ${arm}"
    done
    if [[ -n ${next} ]]; then
        echo "[$(date -u +%FT%T)] ${TAG} ${next}: seed 0 is complete; its seed-1 runs start"
        run_arm "${next}"
        TRIED[$next]=1
        echo "[$(date -u +%FT%T)] ${TAG} ${next} done: seed 1 $(seeds --count "${next}" 1)/9"
        continue
    fi
    [[ -z ${waiting} ]] && break
    [[ ${waiting} != "${told}" ]] && echo "[$(date -u +%FT%T)] ${TAG} waits for the seed-0 runs of:${waiting}"
    told=${waiting}
    idle
    sleep 600
done
echo "[$(date -u +%FT%T)] ${TAG} queue done"
