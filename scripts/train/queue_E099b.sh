#!/usr/bin/env bash
# E099's second stage (docs/experiments/E099_fcgs_without_fm.md): ten held-out scenes, every row, under the head without FM as it was trained (`still`) and untaught, learning inside each scene (`fresh`),
# seeds 0 and 1, in fused kernels (gsclab.fcgs_fused by=fcgs_without_fm). Before them dev's smallest scene once (the way of measuring only, as hand_probes/E099/e099_scene_trial.sh planned it).
# A guest beside the queues; finished scenes are kept. Starts after stage 1 (queue_E099.sh).
#   scripts/train/tmux_run.sh e099b scripts/train/queue_E099b.sh
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
OUT=outputs/E099
HEAD=VPADKGL.att+AT-FM
ARMS="${HEAD},${HEAD}@head=1e-3+fresh=1+mean=1+replay=3+geo:head=3e-3"                          # (gsclab.analysis.fcgs_without_fm WITHOUT)
NEED=(4 5 6)                                  # GB of the card, attempt by attempt
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4 GSCLAB_RAM_RANK=1 GSCLAB_RAM_MARGIN=5 GUARD_READINGS=5 AFTER_KILL=again
say() { echo "[$(date -u +%FT%T)] E099 $*"; }
table() { CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python -m gsclab.analysis.fcgs_without_fm > /dev/null || say "the note's block could not be written"; }
scenes() {  # folder, seed, set...: one logged measurement, three attempts
    local name=$1 seed=$2 attempt need; shift 2
    for attempt in 0 1 2; do
        [[ -f ${OUT}/${name}/results.json ]] && return 0
        need=${NEED[${attempt}]}
        until .venv/bin/python -m gsclab.main_memory room 6 > /dev/null; do sleep 120; done
        say "${name} (attempt $((attempt + 1)), ${need} GB)"
        GSCLAB_GPU_FRACTION=$(awk -v n="${need}" 'BEGIN { printf "%.3f", n / 24 }') scripts/analysis/hand_probes/ops/patient_run_ranked.sh e099_guest "${need}" 120 \
            .venv/bin/python -m gsclab.launch --exp E099 --name "${name}" --module gsclab.fcgs_fused --config "${ROOT}/configs/fcgs/e099.yaml" --output "${OUT}/${name}" --no-ledger \
            --tags "fcgs,memory,without-fm" -- by=fcgs_without_fm mode=scenes "$@" "seed=${seed}" lam=0.0004 memory=R "arms=${ARMS}" "coded=R,${ARMS}" share=0 \
            "marginals=${ROOT}/${OUT}/marginals/seed${seed}.pt" "checkpoint=${ROOT}/${OUT}/train/seed${seed}/checkpoint.pt" < /dev/null
        say "${name}: exit $?"
    done
    [[ -f ${OUT}/${name}/results.json ]] || { say "${name} failed three times: stopping"; exit 1; }
}
until [[ -f ${OUT}/train/seed0/results.json && -f ${OUT}/train/seed1/results.json ]]; do sleep 120; done
table
scenes _trial/scene 0 scene_set=dev scene=23a1c8101358
for seed in 0 1; do scenes "scenes/seed${seed}" "${seed}" scene_set=heldout100f@5/10; table; done
say "stage 2 done"
