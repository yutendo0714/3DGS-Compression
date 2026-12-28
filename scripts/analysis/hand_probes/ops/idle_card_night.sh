#!/usr/bin/env bash
# A night's order for the card: E098's times on a card that does nothing else, then what else waits for such a card, then the queues again, whatever became of the steps before (each has a time limit,
# and a step that fails does not hold up the next one). Every other job has to be stopped by hand before it, with its tmux session.
#   scripts/train/tmux_run.sh night scripts/analysis/hand_probes/ops/idle_card_night.sh "<group of queues>" ...        (scripts/train/restart_queues.sh's groups, those to start again)
set -uo pipefail
prlimit --pid $$ --core=1:1
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
[[ $# -gt 0 ]] || { echo "which queues to start again?"; exit 2; }
say() { echo "[$(date -u +%FT%T)] $*"; }
step() {  # name, seconds, command...
    local name=$1 limit=$2 rc; shift 2
    [[ -f "logs/night/${name}.done" ]] && { say "${name}: done before"; return; }
    say "${name} starts"
    timeout --kill-after=60 "${limit}" "$@" > "logs/night/${name}.log" 2>&1 < /dev/null
    rc=$?
    say "${name}: exit ${rc}"
    [[ ${rc} -eq 0 ]] && date -u +%FT%T > "logs/night/${name}.done"
}
claim() {  # a queue's script, GB: what its jobs hold of the main memory, stated for its process
    local pid; pid=$(pgrep -o -f "^bash scripts/train/$1( |\$)") && .venv/bin/python -m gsclab.main_memory state "${pid}" "$2"
}
mkdir -p logs/night outputs/E094/_trial
LEFT=$(CUDA_VISIBLE_DEVICES= .venv/bin/python -c "import sys; sys.path.insert(0, 'src'); from gsclab.fcgs_times import others; print(*others())")
if [[ -n ${LEFT} ]]; then
    say "the card is still open in: ${LEFT}; nothing measured"
    for p in ${LEFT}; do ps -o pid=,args= -p "${p}" | cut -c1-150; done
else
    step e098 18000 scripts/train/run_E098.sh
    step times_fast 2400 scripts/analysis/hand_probes/E098/e098_fast_times.sh      # (the same codec with two of its loops as single kernels, the smallest scene: a description)
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE
    export MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4
    step split 1200 env GSCLAB_GPU_FRACTION=0.167 .venv/bin/python -W ignore scripts/analysis/hand_probes/E094/e094_measure_split.py outputs/E094/_trial/split.json
    # (the same with fused kernels, as the scenes are measured from here on; the first scene loads the kernels, the second counts)
    step split_fused 2400 env GSCLAB_GPU_FRACTION=0.167 .venv/bin/python -W ignore scripts/analysis/hand_probes/E094/e094_measure_split.py outputs/E094/_trial/split_fused.json 23a1c8101358+da5ec53491ee both fused
    step lanes 3600 .venv/bin/python scripts/analysis/hand_probes/ops/lanes_throughput.py outputs/E094/_trial/lanes_fused.json 1,2,4 23a1c8101358+da5ec53491ee fcgs_fused
    step memory 5400 scripts/analysis/hand_probes/E095/e095_memory_trial.sh &
    step scene 1800 scripts/analysis/hand_probes/E099/e099_scene_trial.sh &
    wait
    step render 900 env PYTHONPATH=src .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gsclab.py -k test_fcgs_render_reconstruct_matches_compress_s_decoded_scene
fi
say "the queues again: $*"
scripts/train/restart_queues.sh "$@"
if grep -q lib_E092_fused scripts/train/queue_E092.sh; then
    claim queue_E092.sh 13.5                  # (its training; the fused measurements ask for their scenes' memory themselves)
else
    claim queue_E092.sh 19.5                  # (a training of 13.5 GB and, when a head is there to measure, an evaluation; to be set again by hand once both are seen)
    claim queue_E092b.sh 6
fi
claim queue_E093_head.sh 13
say "the night's order is done"
