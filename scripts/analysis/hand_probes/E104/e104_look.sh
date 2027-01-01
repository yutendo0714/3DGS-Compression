#!/usr/bin/env bash
# E104's first look: the restorer taught on SPZ's numbers (three of the format's settings, 113 small scenes, 5,000 steps by rows; it goes on from its save), then the sent table in E103's final form on dev's
# 0.81 M and 0.31 M scenes, near against the plain averages against the row alone, each with about as many numbers. NAME: a free guest; GB: of the card for the training; GB_TABLE: for the tables
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
ROOT=$(pwd)
GB=${GB:-3.5} GB_TABLE=${GB_TABLE:-4.6} NAME=${NAME:-e096_guest}
free() { until [[ ! -e logs/gpu_reservations/${NAME}.json ]]; do sleep 5; done; sleep 5; }
free
if [[ ! -f outputs/E104/_trial/plain/results.json ]]; then
    bash scripts/ops/guest.sh ${NAME} ${GB} 3.5 "E104: a look at the training on SPZ's numbers" .venv/bin/python -m gsclab.launch --exp E104 --name _trial/plain --module gsclab.spz_restorer --config ${ROOT}/configs/fcgs/e103.yaml \
        --output ${ROOT}/outputs/E104/_trial/plain --no-ledger -- mode=train "kinds='near,own'" seed=0 "rates='6.5,5.4,4.3'" row_steps=5000 steps=5000 curve_every=2500 most_million=0.75 \
        units=${ROOT}/outputs/E104/units_small.pt dev_million=1.0 > logs/probes/e104_plain.log 2>&1
    rc=$?; echo "[$(date -u +%T)] training: exit ${rc}"; [ ${rc} = 0 ] || exit ${rc}
fi
for kind in "near+means 10740" "means 5620" "own+none 6260"; do
    read -r k each <<< "${kind}"
    free
    bash scripts/ops/guest.sh ${NAME} ${GB_TABLE} 4.0 "E104: the sent table on SPZ's numbers" .venv/bin/python scripts/analysis/hand_probes/E104/spz_table.py outputs/E104/_trial/plain/checkpoint.pt \
        outputs/E104/_trial/table_final.json ${k} 3,0 5.4,4.3,6.5 ${each} steps=2400 at=0.02,0.028,0.04,0.056,0.08,0.11 >> logs/probes/e104_table_final.log 2>&1
    rc=$?; echo "[$(date -u +%T)] ${k}: exit ${rc}"
done
for kind in near+means means own+none; do grep -qF " ${kind} " outputs/E104/_trial/table_final.json || { echo "E104 look: ${kind} is missing"; exit 1; }; done
free
bash scripts/ops/guest.sh ${NAME} 3.4 4.0 "E104: what SPZ's own bits buy" .venv/bin/python scripts/analysis/hand_probes/E104/spz_exchange.py outputs/E104/_trial/exchange.json 0 10 > logs/probes/e104_exchange.log 2>&1
rc=$?; echo "[$(date -u +%T)] exchange: exit ${rc}"; [ ${rc} = 0 ] || exit ${rc}
echo "E104 look done"
