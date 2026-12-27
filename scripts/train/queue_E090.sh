#!/usr/bin/env bash
# E090 (docs/experiments/E090_standard_scenes_protocol.md): the standard scenes' evaluation path (gsclab.standard_scenes)
# on the official 3DGS models, uncompressed: our test PSNR of each of the 13 scenes against the 3DGS paper's Ours-30K
# (H90a, fixed before any run). One logged job (gsclab.launch, W&B), then the verdict (CPU).
# One job beside the other queues: gsclab.gpuroom, 3.5 GB (bicycle's 6.13M Gaussians: 1.45 GB of arrays and what the
# rasteriser needs; the views are judged after the Gaussians have left the card), checked twice 30 s apart, reserved in
# logs/gpu_reservations/e090.json, capped with GSCLAB_GPU_FRACTION. A job that stops without results is tried once
# more; finished scenes are kept. Resumable (a job whose results.json exists is skipped).
#   scripts/train/tmux_run.sh e090 scripts/train/queue_E090.sh
set -uo pipefail
prlimit --pid $$ --core=1:1                   # (a crash would leave the process's whole memory on the Windows disk: wsl-capture-crash)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e090.json
CONFIG=${ROOT}/configs/fcgs/e090.yaml
NEED=3.5
OUT=outputs/E090
CARD_GB=24
export GSCLAB_RAM_MARGIN=5 GSCLAB_RAM_RANK=1   # (each scene asks for its part of the main memory; what E093's measurement waits for is left to it)
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4 OMP_WAIT_POLICY=PASSIVE
trap 'rm -f "${RESERVATION}"' EXIT
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
reserve() {
    until room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
stop() { echo "[$(date -u +%FT%T)] E090 $1: stopping"; release; exit 1; }
job() {  # need, name, overrides...: one logged job (gsclab.launch), tried twice; 0 when its results exist
    local need=$1 name=$2; shift 2
    local out="${OUT}/${name}"
    for attempt in 1 2; do
        [[ -f "${out}/results.json" ]] && break
        reserve "${need}"
        echo "[$(date -u +%FT%T)] E090 ${name} starts (reserved ${need} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${need}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.launch --exp E090 \
            --name "${name}" --module gsclab.standard_scenes --config "${CONFIG}" --output "${out}" --no-ledger \
            --tags "standard,protocol" -- "$@" < /dev/null
        release
    done
    [[ -f "${out}/results.json" ]] && echo "[$(date -u +%FT%T)] E090 ${name} done"
}

# ---------------------------------------------------------------- phase 1: the uncompressed models (H90a)
job "${NEED}" "phase1/uncompressed_30k" || stop "phase 1 failed twice"
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.standard_scenes verdict \
    --results "${OUT}/phase1/uncompressed_30k/results.json" --out "${OUT}/phase1/uncompressed_30k/verdict.json" \
    > "${OUT}/phase1/uncompressed_30k/verdict.log" 2>&1 || stop "the verdict could not be read"
grep "E090 H90a" "${OUT}/phase1/uncompressed_30k/verdict.log"
echo "[$(date -u +%FT%T)] E090 phase 1 done"
