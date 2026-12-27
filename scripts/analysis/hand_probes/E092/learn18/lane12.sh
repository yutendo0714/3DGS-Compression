#!/bin/bash
# lane12.sh <arm>: the rest of the looks that choose E093's ways of learning, with probe 18's head: the shape's white coordinates with one learner for all stages, and fewer steps, on dev's first
# scene; the ways that were ahead on a second scene of two parts (da5ec53491); an untaught head (fresh) on both. By look10.py: every look goes on after a stop; a look that is done is not made again.
S=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
cd /workspace/3DGS-Compression
ARM=$1; CAP=1.55; CK=outputs/E092/_refined/L_4800/checkpoint.pt; ONE=outputs/E092/_parts18; TWO=outputs/E092/_parts18b; A=$S/learn18; B2=$S/learn18b; mkdir -p $B2
export MOMENTS=$A EVERY=1 RAW=0
run() { .venv/bin/python -W ignore "$@" || exit $?; }
look() { # folder of the rows, results' folder, name, variants, streams
  [ -f $2/$3.done ] && return 0
  DICT=$2 run $S/learn/look10.py $CAP $CK $ARM $1 $2/$3.json "$4" 1000000 $5; date -u +%FT%T > $2/$3.done; }
P="head=1e-3+fm=1e-4+ramp=64+mean=1"
W="head=3e-3+fm=3e-4+const=3.33+decay=300+mean=1+white=0.03+ramp=64"
W1="head=1e-3+fm=1e-4+const=10+decay=300+mean=1+white=0.03+ramp=64"
T="thin=131072"
look $ONE $A more_geo "w1cd:$W1;w1cdt:$W1+$T;r0t:$P+$T;w1cdst:$W1+split=1+$T" geo
if [ ! -f $B2/stored ]; then run $S/learn/store_scene.py $CAP $CK $ARM $TWO 7:8 2; touch $B2/stored; fi
for s in fea feq geo; do cp -n $A/moments_$s.pt $B2/; done
export KEEP=1
look $TWO $B2 second_fe "r0:$P;w3cd:$W;r0t:$P+$T;w3cdt:$W+$T" feq,fea
look $TWO $B2 second_geo "r0:$P;w1cd:$W1;w1cds:$W1+split=1;w1cdt:$W1+$T" geo
export KEEP=0
F="fresh=1+replay=1+mean=1"
look $ONE $A fresh "f1:head=1e-3+fm=1e-4+$F;f1h:head=3e-3+fm=1e-4+$F" fea,feq,geo
look $TWO $B2 second_fresh "f1:head=1e-3+fm=1e-4+$F;f1h:head=3e-3+fm=1e-4+$F" fea,feq,geo
exit 0
