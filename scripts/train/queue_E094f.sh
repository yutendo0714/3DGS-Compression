#!/usr/bin/env bash
# E094's real files (docs/experiments/E094_fcgs_combined_rates.md, the addendum of 2026-12-27): the judged arm's files of seed 0 at the three rates, written by the quick codec and read again by
# another process (gsclab.fcgs_rate_files): `still` on all 100 scenes of FCGS's test list, `learning` on every tenth of the list (its 1st, 11th, ...), as registered. A lane beside queue_E094.sh, whose
# measurement of the same scenes the note's block sets beside the files; a script of its own, so that gsclab.gpuroom knows the two apart. Resumable: finished scenes are kept.
#   scripts/train/tmux_run.sh e094f scripts/train/queue_E094f.sh
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e094f.json
WAYS=${ROOT}/configs/fcgs/e094_scenes.yaml    # (written by the addendum's table from E093's verdict)
OUT=outputs/E094
NEED=4.5                                      # the quick codec (as E093's round trip)
RAM=6                                         # GB of main memory that must be free (and GSCLAB_RAM_MARGIN beside) before a job starts
CARD_GB=24
FULL=EPADKGL.att                              # E092's full head
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4
export GSCLAB_RAM_MARGIN=5 GSCLAB_RAM_RANK=1  # (the measurements go first when both wait for the main memory)
trap 'rm -f "${RESERVATION}"' EXIT
stop() { echo "[$(date -u +%FT%T)] E094 files, $1: stopping"; exit 1; }
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "${NEED}" > /dev/null; }
idle() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --idle > /dev/null 2>&1; }          # no claim while waiting for the heads
memory() { .venv/bin/python -m gsclab.main_memory room "${RAM}"; }
reserve() {
    until memory && room && sleep 30 && memory && room; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": ${NEED}}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
of_ways() { .venv/bin/python -c "import sys, yaml; w = yaml.safe_load(open(sys.argv[1])); print($1)" "${WAYS}"; }
until [[ -f "${WAYS}" ]]; do idle; sleep 120; done
HEAD=$(of_ways "w['head']") && JUDGED=$(of_ways "w['judged']") && ARM=$(of_ways "w['arms'][w['judged']]") || stop "no head or arm in ${WAYS}"
case ${JUDGED} in still) SCENES=official ;; learning) SCENES=official/10 ;; *) stop "no such way: ${JUDGED}" ;; esac
echo "[$(date -u +%FT%T)] E094 files of ${ARM} on ${SCENES}"
trained() {  # lambda: seed 0's head
    [[ $1 != 0.0004 ]] && { echo "${OUT}/stage1/lmb$1/seed0"; return; }
    [[ ${HEAD} == "${FULL}" ]] && echo "outputs/E092/stage1/R/seed0" || echo "outputs/E093/head/seed0"
}
for lam in 0.0004 0.0016 0.0001; do
    folder=$(trained "${lam}")
    until [[ -f "${folder}/results.json" && ( ${ARM} != *white=1* || -f "${folder}/coordinates.pt" ) ]]; do idle; sleep 120; done       # (queue_E094.sh makes the coordinates)
    for mode in encode decode; do
        name=files/lmb${lam}/${mode}
        for attempt in 1 2 3; do
            [[ -f "${OUT}/${name}/results.json" ]] && break
            reserve
            echo "[$(date -u +%FT%T)] E094 ${name} starts (reserved ${NEED} GB, attempt ${attempt})"
            GSCLAB_GPU_FRACTION=$(awk -v n="${NEED}" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }') .venv/bin/python -m gsclab.launch --exp E094 --name "${name}" --module gsclab.fcgs_rate_files \
                --config "${ROOT}/configs/fcgs/e094_files.yaml" --output "${OUT}/${name}" --no-ledger --tags "fcgs,memory,final-head,rates,files" -- "mode=${mode}" "arm=E092:R.${ARM}" \
                "checkpoint=${ROOT}/${folder}/checkpoint.pt" "scene_set=${SCENES}" "files=${ROOT}/${OUT}/files/lmb${lam}/bin" "written=${ROOT}/${OUT}/files/lmb${lam}/encode/results.json" < /dev/null
            release
        done
        [[ -f "${OUT}/${name}/results.json" ]] || stop "${name} failed three times"
    done
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_combined_rates > /dev/null || echo "[$(date -u +%FT%T)] E094: the note's block could not be written"
    echo "[$(date -u +%FT%T)] E094 files, lambda ${lam} done"
done
echo "[$(date -u +%FT%T)] E094 files done"
