#!/usr/bin/env bash
# E093's first stage (docs/experiments/E093_fcgs_learning_head.md): the final head, trained in two forms side by side (`head_arms` in configs/fcgs/e093.yaml) on E092's row files (memory R)
# with E092's steps; the form is chosen by seed 0's saving on dev's drawn rows as the note fixes it. A guest beside the queues, as E092's trainings (scripts/analysis/hand_probes/ops/
# patient_run_ranked.sh: it starts only if the card itself has room, gives way to a queue whose job ended, and goes on later with the same bits, gsclab.exact_resume).
# The module is gsclab.fcgs_refined_train, not gsclab.fcgs_final (the same training): the latter loads the ways of learning while decoding, whose code may still change while this runs, and a
# training goes on only with the very modules it began with.
#   scripts/train/tmux_run.sh e093head scripts/train/queue_E093_head.sh [seeds, default "0 1"]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
CONFIG=${ROOT}/configs/fcgs/e093.yaml
OUT=outputs/E093/head
SEEDS=${1:-0 1}
NEED=2.0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4
export GUARD_READINGS=9 AFTER_KILL=again      # (when the card is too full: before E092's trainings, after everything else)
ARMS=$(.venv/bin/python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['head_arms'])" "${CONFIG}") || exit 1
for seed in ${SEEDS}; do
    until [[ -f "outputs/E092/rows/seed${seed}.dev.complete" && -f "outputs/E092/rows/seed${seed}.train.complete" ]]; do sleep 60; done
    for attempt in 1 2 3 4 5 6; do            # (it goes on from its last save)
        [[ -f "${OUT}/seed${seed}/results.json" ]] && break
        echo "[$(date -u +%FT%T)] E093 head seed ${seed} (attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(awk -v n="${NEED}" 'BEGIN { printf "%.3f", n / 24 }') scripts/analysis/hand_probes/ops/patient_run_ranked.sh e093_guest "${NEED}" 120 \
            .venv/bin/python -m gsclab.launch --exp E093 --name "head/seed${seed}" --module gsclab.fcgs_refined_train --config "${CONFIG}" --output "${OUT}/seed${seed}" --no-ledger \
            --tags "fcgs,memory,final-head,train" -- mode=train "seed=${seed}" memory=R "arms=${ARMS}" "rows_dir=${ROOT}/outputs/E092/rows/R" give_way=e093_guest
    done
    [[ -f "${OUT}/seed${seed}/results.json" ]] || { echo "[$(date -u +%FT%T)] E093 head: seed ${seed} failed six times"; exit 1; }
    echo "[$(date -u +%FT%T)] E093 head, seed ${seed}: done"
done
echo "[$(date -u +%FT%T)] E093 head done"
