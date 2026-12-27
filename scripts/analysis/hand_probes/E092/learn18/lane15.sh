#!/bin/bash
# lane14.sh <arm>: as lane12.sh, after its first look: on the shape one learner for all stages in white coordinates at the plain learner's rates (w1cd) was ahead (+0.835) and a quarter of the
# gain went with thin=131072. So the colour streams get w1cd too, and `thin` a milder form (as many steps as rows up to 262,144 of a learner's rows). Both scenes, then the untaught head.
S=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
cd /workspace/3DGS-Compression
ARM=$1; CAP=1.85; CK=outputs/E092/_refined/L_4800/checkpoint.pt; ONE=outputs/E092/_parts18; TWO=outputs/E092/_parts18b; A=$S/learn18; B2=$S/learn18b; mkdir -p $B2
export MOMENTS=$A EVERY=1 RAW=0
run() { .venv/bin/python -W ignore "$@" || exit $?; }
look() { # folder of the rows, results' folder, name, variants, streams
  [ -f $2/$3.done ] && return 0
  DICT=$2 run $S/learn/look10.py $CAP $CK $ARM $1 $2/$3.json "$4" 1000000 $5; date -u +%FT%T > $2/$3.done; }
P="head=1e-3+fm=1e-4+ramp=64+mean=1"
W="head=3e-3+fm=3e-4+const=3.33+decay=300+mean=1+white=0.03+ramp=64"
W1="head=1e-3+fm=1e-4+const=10+decay=300+mean=1+white=0.03+ramp=64"
T="thin=131072"; T2="thin=262144"
second() { [ -f $B2/stored ] || { echo "the second scene is not stored yet"; exit 7; }; for s in fea feq geo; do cp -n $A/moments_$s.pt $B2/; done; }
look $ONE $A geo_t2 "w1cdt2:$W1+$T2;w1cdt5:$W1+thin=524288" geo
# (two learners a look on the colour streams: with four of them feq ran out of its 1.55 GB at 09:30)
look $ONE $A more_fe1 "w1cd:$W1;w1cdt2:$W1+$T2" feq,fea
second
export KEEP=1
look $TWO $B2 second_geo2 "r0:$P;w1cd:$W1;w1cds:$W1+split=1;w1cdt2:$W1+$T2;w1cdt5:$W1+thin=524288" geo
look $TWO $B2 second_fe1 "r0:$P;w1cd:$W1" feq,fea
look $TWO $B2 second_fe2 "w3cd:$W;w3cdt2:$W+$T2" feq,fea
export KEEP=0
look $ONE $A more_fe2 "w3cdt2:$W+$T2;r0t:$P+$T" feq,fea
F="fresh=1+replay=1+mean=1"
look $ONE $A fresh "f1:head=1e-3+fm=1e-4+$F;f1h:head=3e-3+fm=1e-4+$F" fea,feq,geo
look $TWO $B2 second_fresh "f1:head=1e-3+fm=1e-4+$F;f1h:head=3e-3+fm=1e-4+$F" fea,feq,geo
exit 0
