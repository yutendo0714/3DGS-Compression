#!/usr/bin/env bash
# hand_probes/ops/patient_run_ranked.sh with shorter waits (RETRY seconds) and without core files: guarded_run_ranked.sh for a probe that can go on from where it stopped: waits while the card has no room, and starts it again
# after it gave way to a queue (exit 75, ops/give_way.py), once that queue's next job holds its reservation again (or after
# 20 minutes: the queue may be done).
#
#   scripts/ops/eager.sh <name> <GB> <hours> <command> [args...]
#
# <hours>: give up after that long. Exit status: the command's (75 or 1 if the time ran out before it finished).
# GUARD_READINGS (guarded_run_ranked.sh): how long the guest outlives the others when the card is too full. AFTER_KILL=again: started again as
# well after the guard stopped it (exit 137), five minutes later.
set -u
prlimit --pid $$ --core=1:1   # (a crash here is piped to wsl-capture-crash, which writes the process's whole memory to the Windows disk: with a limit of 1 byte the kernel leaves it)
[[ $# -ge 4 ]] || { sed -n 2,11p "$0"; exit 2; }
name=$1; gb=$2; hours=$3; shift 3
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
here=$(pwd)/scripts/analysis/hand_probes/ops
end=$(( $(date +%s) + $(python3 -c "print(int(float('${hours}') * 3600))") ))
holding() { python3 -c "import sys; sys.path.insert(0, '${here}'); from give_way import holding; print(' '.join(sorted(holding())))"; }
rc=1
while [[ $(date +%s) -lt ${end} ]]; do
  before=" $(holding) "
  out=$(mktemp)
  "${here}/guarded_run_ranked.sh" "${name}" "${gb}" "$@" 2>&1 | tee "${out}"
  rc=${PIPESTATUS[0]}
  if grep -q "${name}: no room" "${out}"; then
    rm -f "${out}"; sleep ${RETRY:-60}; continue
  fi
  rm -f "${out}"
  if [[ ${rc} -eq 137 && ${AFTER_KILL:-} == again ]]; then sleep ${RETRY:-60}; continue; fi
  [[ ${rc} -eq 75 ]] || break
  for _ in $(seq 40); do                    # the queues that held a reservation when the probe started
    sleep 30
    now=" $(holding) "; missing=0
    for q in ${before}; do [[ ${now} == *" ${q} "* ]] || missing=1; done
    [[ ${missing} -eq 0 ]] && break
  done
done
exit "${rc}"
