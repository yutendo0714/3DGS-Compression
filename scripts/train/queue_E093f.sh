#!/usr/bin/env bash
# E093's second lane (docs/experiments/E093_fcgs_learning_head.md): the final head that no other scene has taught, going on learning while a scene is decoded (`fresh` in configs/fcgs/e093_scenes.yaml),
# on the scenes of `fresh_set` (heldout100f, all of them), ideal bits and the coder's. The still and the learning head are scripts/train/queue_E093.sh main, beside this queue. A script of its own, so
# that gsclab.gpuroom knows the two lanes apart (it reads a queue's name from its script's).
# It needs E093's checkpoints for the readers' settings and for the form that the note's rule picks on seed 0; the weights that the training left are not used (fcgs_replay's word `fresh`).
# Resumable: finished scenes are kept. The note's block after every seed.
# Since 2026-12-28 the heads' passes are fused kernels (gsclab.fcgs_fused; the note's addendum of that day): they take the scenes that the plain ones (gsclab.fcgs_final) have not finished, in a folder of
# their own (scenes_fused, fresh_fused), and gsclab.analysis.scenes_joined writes the result.
# The scenes' files are checked against their hashes by queue_E093.sh (36 GB: a quarter of an hour of the disk), which starts before this queue.
#   scripts/train/tmux_run.sh e093f scripts/train/queue_E093f.sh
set -uo pipefail
prlimit --pid $$ --core=1:1                    # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
QUEUE=e093f
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/${QUEUE}.json
CONFIG=${ROOT}/configs/fcgs/e093.yaml            # (left as the head's training began with it: a training goes on after a pause only with the very same config)
WAYS=${ROOT}/configs/fcgs/e093_scenes.yaml
OUT=outputs/E093
NEED=4                                         # (a dev scene of 1.25 M Gaussians passed under this cap)
CARD_GB=24
RAM=12                                         # GB of main memory that must be free (and GSCLAB_RAM_MARGIN beside) before the job starts: a dev scene of 1.25 M Gaussians took 12.3 GB, 6.3 of them
                                               # for the rows that the learner draws from again (131,072 a stream however large the scene: feq 3.5, fea 1.85, geo 0.96; kept from scene to scene).
                                               # Each scene then asks for its own part (gsclab.fcgs_final, gsclab.main_memory)
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4
export OMP_WAIT_POLICY=PASSIVE                 # (the processor's own threads sleep between two loops: half of an evaluation's processor time was their spinning)
export GSCLAB_RAM_MARGIN=5                     # (a scene is read once the main memory has room for it and 5 GB beside: gsclab.main_memory)
stop() { echo "[$(date -u +%FT%T)] E093 $1: stopping"; rm -f "${RESERVATION}"; exit 1; }
trap 'rm -f "${RESERVATION}"' EXIT
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
memory() { .venv/bin/python -m gsclab.main_memory room "${RAM}"; }        # (what other jobs have claimed counted off)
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
trained 0                                     # the head's form is picked by the note's rule from seed 0's saving on dev (gsclab.analysis.fcgs_learning_head)
FRESH=$(of fresh) || stop "no arm: the note's addendum on the ways of learning comes first"
echo "[$(date -u +%FT%T)] E093 fresh: ${FRESH} on ${FRESH_SET}"
for seed in 0 1; do
    trained "${seed}"
    scenes fresh "${seed}" "${FRESH}" "${FRESH_SET}"
    .venv/bin/python -m gsclab.analysis.fcgs_learning_head
done
echo "[$(date -u +%FT%T)] E093 fresh done"
