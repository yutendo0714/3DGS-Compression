#!/usr/bin/env bash
# rehearse_step.sh <name> <dev scene> <arms, by the names still, learning, fresh> : the queue's own measurement of a dev scene with the interim V head (lane_v.sh's checkpoint and coordinates) and the
# learner's new passes; what it held of the main memory goes to <name>.hwm
set -u
cd /workspace/3DGS-Compression
S=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
OUT=outputs/E092/_interim; CK=$(pwd)/$OUT/checkpoint.pt; CONFIG=$(pwd)/configs/fcgs/e093.yaml
still=VPADKGL.att+AT
learning="$still@head=1e-3+fm=1e-4+const=10+decay=300+ramp=64+mean=1+white=1+thin=262144+geo:thin=524288"
fresh="$still@head=1e-3+fm=1e-4+fresh=1+mean=1+replay=3+geo:head=3e-3"
ARMS=""; for a in ${3//,/ }; do ARMS+="${ARMS:+,}${!a}"; done
t=$(date +%s); mkdir -p $OUT/$1
.venv/bin/python -W ignore -m gsclab.fcgs_final $CONFIG data.model_path=$(pwd)/$OUT/$1 mode=scenes seed=0 memory=R scene_set=dev scene=$2 "arms=$ARMS" "coded=$ARMS" share=0 checkpoint=$CK > $OUT/$1.log 2>&1 &
pid=$!; bash $S/hwm.sh $pid $OUT/$1.hwm & h=$!
wait $pid; rc=$?; kill $h 2>/dev/null
tail -n 2 $OUT/$1.log | cut -c1-700; echo "$1 rc $rc, $(( $(date +%s) - t )) s; main memory $(tail -n 1 $OUT/$1.hwm 2>/dev/null)"; exit $rc
