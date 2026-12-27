#!/bin/bash
# lane18.sh <arm>: the untaught head's ways on the second scene (da5ec53491, two parts, 1.249 M Gaussians), for E093's `fresh`: per stream the two ways that are ahead on the first one. (fresh3_down's
# look at feq was stopped after 10 of its files: a rate of 1e-2 lost 90 points, 3e-3 falling 7.1, both with jumps; the constant 1e-3 lost 4.4 on the same files, 3e-3 5.3.)
S=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
cd /workspace/3DGS-Compression
ARM=$1; CAP=1.85; CK=outputs/E092/_refined/L_4800/checkpoint.pt; TWO=outputs/E092/_parts18b; A=$S/learn18; B2=$S/learn18b; mkdir -p $B2
export MOMENTS=$A EVERY=1 RAW=0 KEEP=0
run() { .venv/bin/python -W ignore "$@" || exit $?; }
look() { # folder of the rows, results' folder, name, variants, streams
  [ -f $2/$3.done ] && return 0
  DICT=$2 run $S/learn/look10.py $CAP $CK $ARM $1 $2/$3.json "$4" 1000000 $5; date -u +%FT%T > $2/$3.done; }
F="fm=1e-4+fresh=1+mean=1"
look $TWO $B2 second_f3geo "f3h:head=3e-3+replay=3+$F;f3hd:head=3e-3+decay=1000+replay=3+$F" geo
look $TWO $B2 second_f3fea "f3:head=1e-3+replay=3+$F;f3hd:head=3e-3+decay=1000+replay=3+$F" fea
look $TWO $B2 second_f3feq "f3:head=1e-3+replay=3+$F;f3h:head=3e-3+replay=3+$F" feq
exit 0
