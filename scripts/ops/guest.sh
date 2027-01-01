#!/usr/bin/env bash
# guest.sh <guest's name> <GB of the card> <GB of main memory> <what> <command> [args]: a probe on the shared card, once the main memory has room for it. The name is one of
# those that the keeper of empty places knows (configs/autopilot.yaml, `beside`) and that logs/gpu_reservations does not hold now; the GB are what the process may take at most (GSCLAB_GPU_FRACTION).
# It starts only if what the card held over 30 s and its GB stay under 20.5, gives way to the queues, and is started again (RETRY seconds later; AFTER_KILL=again: also when the guard ended it).
# GUARD_READINGS is its rank when the card is too full: trainings 9-10, row files 6, pictures and files 4-5, probes 3-6
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH=src OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_WAIT_POLICY=PASSIVE MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=134217728 MALLOC_ARENA_MAX=4 GUARD_READINGS=${GUARD_READINGS:-4} RETRY=20 GSCLAB_RAM_MARGIN=2.5 GSCLAB_RAM_RANK=1 TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-3}
name=$1 gb=$2 ram=$3 what=$4
shift 4
export GSCLAB_GPU_FRACTION=$(awk -v n="$gb" 'BEGIN { printf "%.4f", n / 24 - 0.004 }')
.venv/bin/python -m gsclab.main_memory wait $$ "$ram" "$what" && bash scripts/ops/eager.sh "$name" "$gb" 3 "$@"
