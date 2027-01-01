#!/usr/bin/env bash
# (Since 2027-01-01 the autopilot does this, and starts what comes next as well: scripts/train/tmux_run.sh autopilot .venv/bin/python scripts/ops/autopilot.py run, with configs/autopilot.yaml. This script
# stays for queues that are not in its list.)
# After the machine restarted (12-03, 12-11, 12-18 and 12-25: every tmux queue and its job is gone), start the queues again
# in configs/gpu_order.txt order, each once the one before it has asked for room (its line in the gpuroom log): started
# all at once, queues ranked lower take the card while higher ones still check their finished runs.
#
#   scripts/train/tmux_run.sh restart scripts/train/restart_queues.sh ["group" ...]
#
# A group is one queue, or several that start together ("e077b e085": both check their fetched scenes for minutes first,
# and their needs fit beside the lanes before them whatever their order). Without arguments: the groups below, the queues
# alive at the last stop; queues that ended since then are to be taken out of the list (a finished queue only finds its
# results and ends). Before this, leave the stopped jobs' folders where they are: a stopped evaluation goes on from its
# next scene (scenes.jsonl), E074's training from its last save (resume.pt, gsclab.exact_resume; without one it starts
# from step 1 and keeps the old records as metrics.stopped_0_<time>.jsonl), and the memory trainers (E084-E089) start
# from step 1 and keep the old records the same way. Only a stopped training of gsclab.fcgs_train's kind (E069, E078,
# E080) adds to an old metrics.jsonl: move its folder to logs/failed_runs.
set -uo pipefail
cd "$(dirname "$0")/../.."
DEC=logs/gpu_reservations/_decisions.log
# (ended: e074c, e074d, e077b, e084's phase 1, e085, e090, e092, e092b, e092rows, e093, e093head, e093r, e094, e094quality, e094r, e094rows, e100rows. Not in the list: e093f, e093g and e094f (e093r and
# e094r wrote their files), and what follows when there is room, by name: e102, e099, e100, e097; e086 to e089 were closed on 12-29; held since 12-26 and 12-27: e084's phase 2, e078, e080, e071, e043b,
# e072, e046a, e046b, e048a, e048b, e044; configs/gpu_order.txt says why. e103train0 and e103train1 are E103's trainings, guests that go on from their last save; e103wait starts e103 when both are there
# and outputs/E103/pictures_allowed exists)
GROUPS_=("e095" "e103train0 e103train1" "e103wait" "e096")
[[ $# -gt 0 ]] && GROUPS_=("$@")
# reservations of jobs that are gone: written before this start, or by a process that no longer lives
.venv/bin/python - <<'PY'
import sys
sys.path.insert(0, "src")
import json

from gsclab import gpuroom as G

started = G._start_time(1)
for f in sorted(G.RESERVATIONS.glob("[!_]*.json")):
    entry = json.loads(f.read_text())
    if f.stat().st_mtime < started or not G.alive(int(entry["pid"])):
        print(f"stale reservation removed: {f.name} {entry}")
        f.unlink()
PY
start() {
    local q=$1 args=()
    case ${q} in e074c|e074d) args=(G3e) ;; e069t) args=(80k) ;; e093) args=(main) ;; e103train0) args=(0 e092_guest 6) ;; e103train1) args=(1 e094_guest 6) ;; esac      # e074c/d: V*, phase 1's rule
    if tmux has-session -t "=${q}" 2>/dev/null; then echo "${q}: its session exists; left alone"; return 1; fi
    local script=scripts/train/queue_E${q#e}.sh
    case ${q} in e092rows) script=scripts/train/queue_E092_rows.sh ;; e094rows) script=scripts/train/queue_E094_rows.sh ;; e094quality) script=scripts/train/queue_E094_quality.sh ;; e093head) script=scripts/train/queue_E093_head.sh ;;
        e100rows) script=scripts/train/queue_E100_rows.sh ;; e103train0 | e103train1) script=scripts/train/queue_E103_train.sh ;; e103wait) script=scripts/train/wait_E103.sh ;; esac      # (the row files and E093's heads: guests, or the CPU alone)
    scripts/train/tmux_run.sh "${q}" "${script}" "${args[@]}"
}
wait_decision() {  # queue, byte offset, seconds (0: no limit)
    local q=$1 off=$2 limit=$3 t0; t0=$(date +%s)
    until tail -c +$((off + 1)) "${DEC}" | grep -a -q " ${q} need"; do
        [[ ${limit} -gt 0 && $(( $(date +%s) - t0 )) -gt ${limit} ]] && break
        if ! tmux list-panes -t "=${q}" -F '#{pane_dead}' 2>/dev/null | grep -q 0; then
            echo "[$(date -u +%FT%T)] ${q}: its script ended before asking for room"; return 1
        fi
        sleep 5
    done
    echo "[$(date -u +%FT%T)] ${q}: first decision: $(tail -c +$((off + 1)) "${DEC}" | grep -a " ${q} need" | head -n 1 | cut -c1-70)"
}
for group in "${GROUPS_[@]}"; do
    off=$(stat -c %s "${DEC}")
    started=()
    for q in ${group}; do start "${q}" && started+=("${q}"); done
    # e046b waits for other runs before it asks, E092's, E093's and E094's lanes for a trained head, and the guests never ask: at most 300 s (5 s) for them
    for q in "${started[@]}"; do wait_decision "${q}" "${off}" "$(case ${q} in e046b | e092 | e092b | e093 | e093f | e093g | e093r | e094r | e094f | e095 | e096) echo 300 ;; e092rows | e094 | e094rows | e094quality | e093head | e099 | e100 | e100rows | e102 | e103train0 | e103train1 | e103wait) echo 5 ;; *) echo 0 ;; esac)"; done
done
echo "[$(date -u +%FT%T)] all restarted"
# the records of the machine's state (hourly, and of Windows' video memory manager every minute; no GPU memory held)
recorder() { tmux has-session -t "=$1" 2>/dev/null || tmux new-session -d -s "$1" "cd $(pwd) && $2 >> logs/$3.log 2>&1"; }
OPS=scripts/analysis/hand_probes/ops
# (the keeper of empty places: without it the long trainings beside the queues leave the card at every end of a queue's job; it ends by itself after 48 hours: gsclab.gpuroom counts its places as 0 GB)
recorder keepall "exec python3 ${OPS}/keep_places.py e094 e094r e094f e093r e095 e103 e096 e097 e099 e100 e102 e104 e092_guest=0.3 e093_guest=0.3 e094_guest=0.3 e094_rows0=0.3 e094_rows1=0.3 e095_guest=0.3 e096_guest=0.3 e099_guest=0.3 e100_guest=0.3" keepall
recorder health ".venv/bin/python ${OPS}/gpu_health.py --every 3600" gpu_health
recorder vidmm "python3 ${OPS}/gpu_vidmm.py" gpu_vidmm
