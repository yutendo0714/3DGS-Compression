#!/usr/bin/env bash
# E093's second stage (docs/experiments/E093_fcgs_learning_head.md): the final head still, going on learning on the scene's own decoded rows, and a head that no other scene has taught going on
# learning (`runs` in configs/fcgs/e093_scenes.yaml, written by the note's addendum; the head's form by the note's rule), on heldout100f. After scripts/train/queue_E093_head.sh, whose checkpoints it waits for.
#   1. the coordinates the learners take their steps in, from the training rows (gsclab.fcgs_final mode=coordinates), beside each seed's checkpoint;
#   2. the learning arm's file written by the quick codec in one process and decoded in another (the first 200,000 Gaussians of dev's first scene);
#   3. every arm on every row (a learner cannot leave a file out), with the coder's bits.
# Two lanes side by side: `main` takes these steps with the still and the learning head; `fresh` measures the untaught head on the scenes of `fresh_set`, which needs neither 1 nor 2.
# Resumable: finished steps and scenes are kept. The note's block after every seed.
# Since 2026-12-28 the heads' passes are fused kernels (gsclab.fcgs_fused; the note's addendum of that day): they take the scenes that the plain ones (gsclab.fcgs_final) have not finished, in a folder of
# their own (scenes_fused, fresh_fused), and gsclab.analysis.scenes_joined writes the result.
#   scripts/train/tmux_run.sh e093 scripts/train/queue_E093.sh main
#   scripts/train/tmux_run.sh e093f scripts/train/queue_E093.sh fresh
set -uo pipefail
prlimit --pid $$ --core=1:1                    # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
LANE=${1:?main or fresh}
case ${LANE} in main) QUEUE=e093 ;; fresh) QUEUE=e093f ;; *) echo "main or fresh, not ${LANE}"; exit 2 ;; esac
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/${QUEUE}.json
CONFIG=${ROOT}/configs/fcgs/e093.yaml            # (left as the head's training began with it: a training goes on after a pause only with the very same config)
WAYS=${ROOT}/configs/fcgs/e093_scenes.yaml
OUT=outputs/E093
NEED=4                                         # the scenes: dev's heaviest (2.35 M Gaussians, 3 parts) with the still and the learning head ran out at 3.0 GiB, not at 4.0
CODEC_NEED=4.5                                 # the codec's round trip (probe 18's head, 200,000 Gaussians, this cap: at most 2.86 GiB allocated, equal in both processes)
CARD_GB=24
case ${LANE} in main) RAM=10 ;; fresh) RAM=16 ;; esac   # GB of main memory that must be free before a job starts: that scene took 7.5, each more part adds 0.6;
                                               # the rows that a learner with replay draws from take 6.3 more (feq 3.5, fea 1.85, geo 0.96)
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4
export OMP_WAIT_POLICY=PASSIVE                 # (the processor's own threads sleep between two loops: half of an evaluation's processor time was their spinning)
export GSCLAB_RAM_MARGIN=5                     # (a scene is read once the main memory has room for it and 5 GB beside: gsclab.main_memory)
stop() { echo "[$(date -u +%FT%T)] E093 $1: stopping"; rm -f "${RESERVATION}"; exit 1; }
trap 'rm -f "${RESERVATION}"' EXIT
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
memory() { awk -v need="${RAM}" '/^MemAvailable/ { exit !($2 / 1048576 >= need) }' /proc/meminfo; }
reserve() {                                   # GB: waits for the room (main memory first), states it, and caps what the job may take of the card
    until memory && room "$1" && sleep 30 && memory && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
    export GSCLAB_GPU_FRACTION=$(awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }')
}
release() { rm -f "${RESERVATION}"; }
trained() { until [[ -f "${OUT}/head/seed$1/results.json" ]]; do sleep 120; done; }
of() { .venv/bin/python -m gsclab.analysis.fcgs_learning_head arms | .venv/bin/python -c "import json, sys; print(json.load(sys.stdin)[sys.argv[1]])" "$1"; }
FRESH_SET=$(.venv/bin/python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['fresh_set'])" "${WAYS}") || stop "no scenes for the untaught head in the config"
coordinates() {                               # seed: beside its checkpoint
    local ckpt="${ROOT}/${OUT}/head/seed$1/checkpoint.pt"
    [[ -f "$(dirname "${ckpt}")/coordinates.pt" ]] && return 0
    reserve "${NEED}"
    .venv/bin/python -W ignore -m gsclab.fcgs_final "${CONFIG}" "data.model_path=${ROOT}/${OUT}/coordinates/seed$1" mode=coordinates "seed=$1" "arms=${STILL}" "checkpoint=${ckpt}" \
        "rows_dir=${ROOT}/outputs/E092/rows/R/seed$1" slopes=0 damping=0.03
    release
    [[ -f "$(dirname "${ckpt}")/coordinates.pt" ]] || stop "no coordinates for seed $1"
    echo "[$(date -u +%FT%T)] E093 coordinates of seed $1 done"
}
codec() {                                     # the learning arm's file, written in one process and decoded in another
    local folder=${OUT}/codec ckpt=${ROOT}/${OUT}/head/seed0/checkpoint.pt ply
    [[ -f "${folder}/checked" ]] && return 0
    mkdir -p "${folder}"
    ply=$(CUDA_VISIBLE_DEVICES= .venv/bin/python -c "from gsclab.fcgs_train import splits; print(splits()['dev'][0])")
    reserve "${CODEC_NEED}"
    .venv/bin/python -W ignore -m gsclab.fcgs_quick_codec encode "${ply}" "${folder}/scene.bin" --arm "E092:R.${LEARNING}" --checkpoint "${ckpt}" --rows 200000 --parts 1 \
        && .venv/bin/python -W ignore -m gsclab.fcgs_quick_codec decode "${folder}/scene.bin" "${folder}/decoded.pt" --checkpoint "${ckpt}"
    release
    .venv/bin/python -m gsclab.fcgs_codec check "${folder}/scene.bin" "${folder}/decoded.pt" || stop "the file does not decode exactly"
    date -u +%FT%T > "${folder}/checked"
    echo "[$(date -u +%FT%T)] E093 the file of ${LEARNING} decodes exactly in another process"
}
measured() { [[ -f "$1/scenes.jsonl" ]] && wc -l < "$1/scenes.jsonl" || echo 0; }          # folder: how many of the set's scenes the plain kernels had finished in it (2026-12-28; whole lines)
join() {                                      # folder, set, the folder of the fused kernels: the result that the analyses read
    .venv/bin/python -m gsclab.analysis.scenes_joined "$1" "$2" $([[ -f "$1/scenes.jsonl" ]] && echo "$1") "$3"
}
scenes() {                                    # folder, seed, arms, set: FM, R and the arms on every row
    local out="${OUT}/$1/seed$2" fast="${OUT}/$1_fused/seed$2" attempt kept
    kept=$(measured "${out}")
    for attempt in 1 2 3; do                  # (finished scenes are kept)
        [[ -f "${out}/results.json" || -f "${fast}/results.json" ]] && break
        reserve "${NEED}"
        echo "[$(date -u +%FT%T)] E093 $1 seed $2 starts after ${kept} scenes (reserved ${NEED} GB, attempt ${attempt})"
        .venv/bin/python -m gsclab.launch --exp E093 --name "$1_fused/seed$2" --module gsclab.fcgs_fused --config "${CONFIG}" \
            --output "${fast}" --no-ledger --tags "fcgs,memory,final-head,learning" -- mode=scenes "seed=$2" memory=R "scene_set=$4@$((kept + 1))" \
            "arms=$3" "coded=$3" share=0 "checkpoint=${ROOT}/${OUT}/head/seed$2/checkpoint.pt" < /dev/null
        release
    done
    [[ -f "${out}/results.json" ]] || join "${out}" "$4" "${fast}" || stop "$1 of seed $2 failed three times"
}
.venv/bin/python -m gsclab.verified heldout100f || stop "heldout100f's files do not verify"
trained 0                                     # the head's form is picked by the note's rule from seed 0's saving on dev (gsclab.analysis.fcgs_learning_head)
STILL=$(of still) && LEARNING=$(of learning) && FRESH=$(of fresh) || stop "no arms: the note's addendum on the ways of learning comes first"
echo "[$(date -u +%FT%T)] E093 still: ${STILL}; learning: ${LEARNING}; fresh: ${FRESH} on ${FRESH_SET}"
for seed in 0 1; do
    trained "${seed}"
    if [[ ${LANE} == fresh ]]; then
        scenes fresh "${seed}" "${FRESH}" "${FRESH_SET}"
    else
        coordinates "${seed}"
        [[ ${seed} == 0 ]] && codec
        scenes scenes "${seed}" "${STILL},${LEARNING}" heldout100f
    fi
    .venv/bin/python -m gsclab.analysis.fcgs_learning_head
done
echo "[$(date -u +%FT%T)] E093 ${LANE} done"
