#!/usr/bin/env bash
# Run a hand probe beside the queues when gsclab.gpuroom's reservations are full but the card is not (2026-12-25: 20.5 of
# 21.5 GB reserved, 11 to 18 GB resident). The reservations are the jobs' caps; this goes by what the card holds instead,
# read from Windows without nvidia-smi (gsclab.wddm).
#
#   scripts/analysis/hand_probes/ops/guarded_run_ranked.sh <name> <GB> <command> [args...]
#
# - Starts only if the most the card held over 30 s plus <GB> stays within 20.5 GB. <GB> is the probe's own cap: the
#   command must set it (GSCLAB_GPU_FRACTION or set_per_process_memory_fraction).
# - Keeps logs/gpu_reservations/<name>.json while it runs, so no queue starts a job on top of it. A queue whose job ends
#   meanwhile waits for the probe: keep it shorter than the time to the next end, or small enough to fit beside its next job.
# - Kills the probe if Windows starts paging (resident below 97 % of committed) or the card holds more than 22 GB, in
#   GUARD_READINGS readings in a row 2 s apart (3 by default). Guests with fewer readings go first: what they held is free again before a guest with
#   more has counted to the end (2026-12-26 15:13: two guests of three readings were stopped within one second, though one would have been enough).
set -u
[[ $# -ge 3 ]] || { sed -n 2,15p "$0"; exit 2; }
name=$1; gb=$2; shift 2
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." || exit 1
export PYTHONPATH="$(pwd)/src${PYTHONPATH:+:${PYTHONPATH}}"
RES=logs/gpu_reservations/${name}.json
[[ ! -e ${RES} ]] || { echo "${RES} exists"; exit 1; }
python3 - "${gb}" <<'PY' || { echo "[$(date -u +%FT%T)] ${name}: no room"; exit 1; }
import sys
import time

from gsclab.wddm import Card

card, held = Card(), []
for _ in range(30):
    held.append(card.segment(card.own)["committed"])
    time.sleep(1)
print(f"held over 30 s: at most {max(held):.2f} GB, now {held[-1]:.2f}", flush=True)
sys.exit(0 if max(held) + float(sys.argv[1]) <= 20.5 else 1)
PY
echo "{\"pid\": $$, \"gb\": ${gb}}" > "${RES}"
trap 'rm -f "${RES}"' EXIT
echo "[$(date -u +%FT%T)] ${name} starts (${gb} GB)"
setsid "$@" < /dev/null &
pid=$!
python3 - "${pid}" "${GUARD_READINGS:-3}" <<'PY' &
import os
import signal
import sys
import time

from gsclab.wddm import Card

pid, most, card, bad, top = int(sys.argv[1]), int(sys.argv[2]), Card(), 0, 0.0
while os.path.exists(f"/proc/{pid}"):
    s = card.segment(card.own)
    top = max(top, s["committed"])
    bad = bad + 1 if s["resident"] < 0.97 * s["committed"] or s["committed"] > 22 else 0
    if bad >= most:
        print(time.strftime("%H:%M:%S", time.gmtime()), f"guard: {s['resident']:.2f} of {s['committed']:.2f} GB resident: "
              "the probe is stopped", flush=True)
        os.killpg(pid, signal.SIGKILL)
        break
    time.sleep(2)
print(f"guard: the most the card held was {top:.2f} GB", flush=True)
PY
guard=$!
wait "${pid}"; rc=$?
wait "${guard}"
echo "[$(date -u +%FT%T)] ${name} exit ${rc}"
exit "${rc}"
