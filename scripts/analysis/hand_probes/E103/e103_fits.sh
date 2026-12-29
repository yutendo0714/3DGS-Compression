#!/usr/bin/env bash
# The fits of the look at what the decoder can take back of a colour's error (e103_fit.py), one after the other: with the neighbours and without, at each rate.
#   e103_fits.sh <steps> [<lambda ...>]
P=scripts/analysis/hand_probes/E103
L=outputs/E103/_look
steps=$1
shift
for lam in "${@:-0.0016}"; do
    for kind in near own; do
        [[ -f ${L}/fit_${kind}_${lam}.json ]] || .venv/bin/python -W ignore ${P}/e103_fit.py ${L}/rows ${L}/fit_${kind}_${lam}.json "${lam}" ${kind} "${steps}" || exit 1
    done
done
