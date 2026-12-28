#!/usr/bin/env bash
# E100 (docs/experiments/E100_spz_base.md): SPZ's symbols under the heads that read a scene's own decoded rows, on ten scenes of FCGS's test list, seeds 0 and 1. It fills gaps: a guest beside the
# queues, after the measurements that E092's to E096's verdicts need; it may be stopped by hand at any time (its session and its python) and started again (finished runs and scenes are kept, a
# training goes on from its last save). The trainings and the scenes are gsclab.spz_base's in fused kernels (gsclab.fcgs_fused_train, gsclab.fcgs_fused; the note's addendum of 2026-12-28). The row files and the channels' mixtures first: queue_E100_rows.sh.
#   scripts/train/tmux_run.sh e100 scripts/train/queue_E100.sh [steps, default "coders quality untaught train trained"] [seeds, default "0 1"]
#     coders     what the format and the general compressors need (the CPU only)
#     quality    the pictures of the uncompressed scenes and of SPZ's
#     untaught   stage 1: two heads that no scene has taught, with and without the memory, learning inside each scene
#     train      stage 2: the same two heads trained on E069's 480 scenes, side by side
#     trained    stage 2: these as they are, and the one with the memory going on learning
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
CONFIG=${ROOT}/configs/fcgs/e100.yaml
OUT=outputs/E100
SCENES=official@5/10
STEPS=${1:-coders quality untaught train trained}
SEEDS=${2:-0 1}
MEMORY_HEAD=VPADKGL.att+AT-FM BLIND_HEAD=FAKG.att-FM
FRESH="@head=1e-3+fresh=1+mean=1+replay=3+geo:head=3e-3"                                        # (E093's and E099's untaught way)
LEARNING="@head=1e-3+const=10+decay=300+ramp=64+mean=1+white=1+thin=262144+geo:thin=524288"     # (E093's `learning`; there is no FM here whose networks could learn too)
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4
export GSCLAB_RAM_RANK=1 GSCLAB_RAM_MARGIN=${GSCLAB_RAM_MARGIN:-6}
export GUARD_READINGS=5 AFTER_KILL=again      # (when the card is too full: before every measurement and training of the queues)
say() { echo "[$(date -u +%FT%T)] E100 $*"; }
stop() { say "$1: stopping"; exit 1; }
memory() { .venv/bin/python -m gsclab.main_memory "$@"; }
job() {  # GB of the card, GB of the main memory, name, overrides...: one logged job (gsclab.launch) of gsclab.spz_base as a guest, three attempts. A training's memory is claimed for as long
         # as it runs; the other modes ask for each scene's part themselves, so here it is only looked whether they could begin
    local need=$1 ram=$2 name=$3 attempt module=gsclab.spz_base by=(); shift 3
    case $1 in mode=train) module=gsclab.fcgs_fused_train by=(by=spz_base) ;; mode=scenes) module=gsclab.fcgs_fused by=(by=spz_base) ;; esac
    for attempt in 1 2 3; do
        [[ -f "${OUT}/${name}/results.json" ]] && return 0
        if [[ $1 == mode=train ]]; then memory wait $$ "${ram}" "E100 ${name}" || exit 1; else until memory room "${ram}" > /dev/null; do sleep 120; done; fi
        say "${name} (attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(awk -v n="${need}" 'BEGIN { printf "%.3f", n / 24 }') scripts/analysis/hand_probes/ops/patient_run_ranked.sh e100_guest "${need}" 120 \
            .venv/bin/python -m gsclab.launch --exp E100 --name "${name}" --module "${module}" --config "${CONFIG}" --output "${OUT}/${name}" --no-ledger --tags "spz,memory,without-fm" -- "${by[@]}" "$@"
        say "${name}: exit $?"
        [[ $1 == mode=train ]] && memory drop $$ > /dev/null
    done
    [[ -f "${OUT}/${name}/results.json" ]] || stop "${name} failed three times"
}
block() { CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python -m gsclab.analysis.spz_base > /dev/null || say "the note's block could not be written"; }

for step in ${STEPS}; do
    say "${step}"
    case ${step} in
        coders)
            CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python scripts/analysis/hand_probes/E100/e100_other_coders.py "${OUT}/other_coders.json" "${SCENES}" || stop "${step}"
            block ;;
        quality)
            job 3 2 quality mode=quality "scene_set=${SCENES}" "marginals=" && block ;;
        *)
            for seed in ${SEEDS}; do
                MARGINALS=${ROOT}/${OUT}/marginals/seed${seed}.pt
                until [[ -f "${MARGINALS}" && -f "${OUT}/rows/seed${seed}.dev.complete" ]]; do sleep 60; done
                case ${step} in
                    untaught)
                        [[ -f "${OUT}/untaught/seed${seed}.pt" ]] || CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python -m gsclab.spz_base untaught "${CONFIG}" "seed=${seed}" "marginals=${MARGINALS}" \
                            "checkpoint=${ROOT}/${OUT}/untaught/seed${seed}.pt" || stop "${step}, seed ${seed}"
                        job 3 3 "stage1/seed${seed}" mode=scenes "seed=${seed}" "scene_set=${SCENES}" "marginals=${MARGINALS}" "checkpoint=${ROOT}/${OUT}/untaught/seed${seed}.pt" \
                            "arms=${MEMORY_HEAD}${FRESH},${BLIND_HEAD}${FRESH}" ;;
                    train)
                        job 2 4 "train/seed${seed}" mode=train "seed=${seed}" "marginals=${MARGINALS}" give_way=e100_guest
                        [[ -f "${OUT}/train/seed${seed}/coordinates.pt" ]] || job 2 3 "coordinates/seed${seed}" mode=coordinates "seed=${seed}" "marginals=${MARGINALS}" \
                            "checkpoint=${ROOT}/${OUT}/train/seed${seed}/checkpoint.pt" "arms=${MEMORY_HEAD}" ;;
                    trained)
                        job 3 3 "stage2/seed${seed}" mode=scenes "seed=${seed}" "scene_set=${SCENES}" "marginals=${MARGINALS}" "checkpoint=${ROOT}/${OUT}/train/seed${seed}/checkpoint.pt" \
                            "arms=${MEMORY_HEAD},${BLIND_HEAD},${MEMORY_HEAD}${LEARNING}" ;;
                    *) stop "no step ${step}" ;;
                esac
                block
            done ;;
    esac
done
say "done"
