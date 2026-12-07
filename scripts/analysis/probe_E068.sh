#!/usr/bin/env bash
# E068's containers (docs/experiments/E068_final_evaluation.md): every O3 + A run of the final evaluation coded again
# with the final container (gsclab.stack_recode --head p3 --exp E068: E059's rule for L, ReCo-P/s's head P3(8), the
# container's checks, side and stack evaluated on the test views). Runs whenever an O3 + A run without a container
# exists (gsclab.analysis.final_eval --jobs stack), one at a time after gsclab.gpuroom: 4.5 GB, or 8 GB for runs with
# more than 240,000 anchors (the development's largest had 235,000; the held-out scenes have up to about 450,000); a
# run that stops without a report is tried once more with 3 GB more. gsclab.capped with 4 threads. Ends when the
# training queue (logs/e068.log) is done and no run is left; the note's results block is written after each run.
#   scripts/train/tmux_run.sh e068p scripts/analysis/probe_E068.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.4f", n / c }'; }
plus() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.1f", a + b }'; }
analyse() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.final_eval > /dev/null < /dev/null || true; }
declare -A FAILED=()
echo "[$(date -u +%FT%T)] E068 container probe waits for O3 + A runs"
while true; do
    RUNS=()
    while read -r line; do
        [[ -n ${line} && -z ${FAILED[${line#* }]:-} ]] && RUNS+=("${line}")
    done < <(CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.final_eval --jobs stack)
    if (( ${#RUNS[@]} == 0 )); then
        if grep -q "E068 queue done" logs/e068.log 2>/dev/null; then
            break
        fi
        sleep 300
        continue
    fi
    for job in "${RUNS[@]}"; do
        read -r gb run <<< "${job}"
        report="outputs/E068/${run#"${ROOT}/outputs/"}/stack_recode.json"
        for need in "${gb}" "$(plus "${gb}" 3)"; do
            [[ -f "${report}" ]] && break
            until .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "${need}" > /dev/null; do sleep 120; done
            echo "[$(date -u +%FT%T)] E068 container ${run#"${ROOT}/outputs/E068/"} starts (${need} GB)"
            (cd third_party/COSA-GS && PYTHONPATH="${ROOT}/src:$(pwd)" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
                PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ../../.venv/bin/python -m gsclab.capped \
                --gpu-fraction "$(fraction "${need}")" --threads 4 --report-peak \
                gsclab.stack_recode --head p3 --exp E068 "${run}" < /dev/null 2>&1 \
                | grep --line-buffered -v -i "warning\|laspy\|detach()\|return float\|^$\|Reading camera")
        done
        if [[ ! -f "${report}" ]]; then
            FAILED[${run}]=1
            echo "[$(date -u +%FT%T)] E068 container ${run#"${ROOT}/outputs/E068/"} failed twice: skipped"
        fi
        analyse
    done
done
analyse
echo "[$(date -u +%FT%T)] E068 container probe done"
