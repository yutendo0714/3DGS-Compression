#!/bin/bash
# lane17.sh <arm>: the untaught head's further looks for E093's `fresh` (whatever saves most on dev, replays 0-3 and rates included): three replays at both rates on the first scene, cheapest stream first,
# then a high rate that falls; the second scene is asked with the ways that are ahead once these are read.
S=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
cd /workspace/3DGS-Compression
ARM=$1; CAP=1.85; CK=outputs/E092/_refined/L_4800/checkpoint.pt; ONE=outputs/E092/_parts18; TWO=outputs/E092/_parts18b; A=$S/learn18; B2=$S/learn18b; mkdir -p $B2
export MOMENTS=$A EVERY=1 RAW=0 KEEP=0
run() { .venv/bin/python -W ignore "$@" || exit $?; }
look() { # folder of the rows, results' folder, name, variants, streams
  [ -f $2/$3.done ] && return 0
  DICT=$2 run $S/learn/look10.py $CAP $CK $ARM $1 $2/$3.json "$4" 1000000 $5; date -u +%FT%T > $2/$3.done; }
F="fm=1e-4+fresh=1+mean=1"
look $ONE $A fresh3_geo "f3:head=1e-3+replay=3+$F;f3h:head=3e-3+replay=3+$F" geo
look $ONE $A fresh3_fea "f3:head=1e-3+replay=3+$F;f3h:head=3e-3+replay=3+$F" fea
look $ONE $A fresh3_feq "f3:head=1e-3+replay=3+$F;f3h:head=3e-3+replay=3+$F" feq
look $ONE $A fresh3_down "f3d:head=1e-2+decay=300+replay=3+$F;f3hd:head=3e-3+decay=1000+replay=3+$F" geo,fea,feq
exit 0
