#!/usr/bin/env bash
# Do the heaviest scenes pass under the 4 GB that queue_E094.sh and queue_E095.sh reserve for a scene's measurement, and with how much of the main memory? bicycle (6.13 M Gaussians, seven parts) at
# lambda 4e-4, and dev's largest scene (4.48 M, five parts) at 1e-4, where more rows take the feq path; the final head, as it was trained and learning. Both at once, on a card that does nothing else
# (after E098, before the queues start again). Only the peaks are read here: the scenes' savings belong to E094 and E095.
#   scripts/train/tmux_run.sh memtrial scripts/analysis/hand_probes/E095/e095_memory_trial.sh
set -uo pipefail
prlimit --pid $$ --core=1:1
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
ROOT=$(pwd)
OUT=outputs/E095/_trial/memory
CKPT=${ROOT}/outputs/E093/head/seed0/checkpoint.pt
MODULE=${MODULE:-gsclab.fcgs_fused}            # (the heads' passes in fused kernels, as E094's and E095's scenes will be measured; gsclab.fcgs_final: the plain ones)
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4 GSCLAB_RAM_MARGIN=5 GSCLAB_RAM_RANK=1
ARMS=$(CUDA_VISIBLE_DEVICES= .venv/bin/python - <<'P'
import yaml
runs = yaml.safe_load(open("configs/fcgs/e093_scenes.yaml"))["runs"]
print(",".join(runs[k].format(head="VPADKGL.att+AT") for k in ("still", "learning")))
P
) || exit 1
one() {  # name, scene set, scene, lambda
    [[ -f "${OUT}/$1/results.json" ]] && return 0
    GSCLAB_GPU_FRACTION=0.167 .venv/bin/python -m gsclab.launch --exp E095 --name "_trial/memory/$1" --module "${MODULE}" --config "${ROOT}/configs/fcgs/e093.yaml" --output "${OUT}/$1" --no-ledger \
        --tags "fcgs,memory,final-head,trial" -- mode=scenes "scene_set=$2" "scene=$3" seed=0 "lam=$4" memory=R "arms=${ARMS}" "coded=R,${ARMS}" share=0 "checkpoint=${CKPT}" < /dev/null
    local rc=$?                               # (before the echo: its $(date) would reset it)
    echo "[$(date -u +%FT%T)] $1: exit ${rc}"
}
mkdir -p "${OUT}"
one bicycle standard bicycle 0.0004 > "${OUT}/bicycle.log" 2>&1 &
one dev_largest dev b19269cae4 0.0001 > "${OUT}/dev_largest.log" 2>&1 &
wait
grep -h "^\[scenes\]\|exit\|OutOfMemory" "${OUT}"/*.log | cut -c1-120
[[ -f "${OUT}/bicycle/results.json" && -f "${OUT}/dev_largest/results.json" ]]
