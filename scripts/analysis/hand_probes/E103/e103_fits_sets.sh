#!/usr/bin/env bash
# e103_fits_sets.sh <folder of rows> <folder of fits> <steps> "<rates>" "<sets>" [<training scenes at most>]: the restoring networks one after the other (E103, a look before its note)
set -u
cd /workspace/3DGS-Compression
rows=$1 fits=$2 steps=$3 rates=$4 kinds=$5 most=${6:-1000000}
for lam in ${rates}; do
    for sets in ${kinds}; do
        out="${fits}/sets_${sets}_${lam}.json"
        [[ -f "${out}" ]] && continue
        echo "== lambda ${lam}, sets ${sets}"
        .venv/bin/python -W ignore scripts/analysis/hand_probes/E103/e103_fit_sets.py "${rows}" "${out}" "${lam}" "${sets}" "${steps}" 256 0 "${most}" || exit $?
    done
done
echo "all fits done"
