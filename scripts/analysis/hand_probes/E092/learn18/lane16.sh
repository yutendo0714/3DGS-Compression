#!/bin/bash
# lane16.sh <arm>: the looks that E093's rule still needs (docs/experiments/E093_fcgs_learning_head.md), after lane15's first two on the second scene, in the order of what they decide: fea's rate
# and `thin` on the second scene; feq with a learner of its own for the first stage, at the rate that is ahead (white 1x), on both; fea's `thin` on the first; then the untaught head: one replay
# at two rates on the first scene. What it needs further (three replays, the second scene) is asked when these are read.
S=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
cd /workspace/3DGS-Compression
ARM=$1; CAP=1.85; CK=outputs/E092/_refined/L_4800/checkpoint.pt; ONE=outputs/E092/_parts18; TWO=outputs/E092/_parts18b; A=$S/learn18; B2=$S/learn18b; mkdir -p $B2
export MOMENTS=$A EVERY=1 RAW=0 KEEP=0
run() { .venv/bin/python -W ignore "$@" || exit $?; }
look() { # folder of the rows, results' folder, name, variants, streams
  [ -f $2/$3.done ] && return 0
  DICT=$2 run $S/learn/look10.py $CAP $CK $ARM $1 $2/$3.json "$4" 1000000 $5; date -u +%FT%T > $2/$3.done; }
W="head=3e-3+fm=3e-4+const=3.33+decay=300+mean=1+white=0.03+ramp=64"
W1="head=1e-3+fm=1e-4+const=10+decay=300+mean=1+white=0.03+ramp=64"
T2="thin=262144"; F="fresh=1+mean=1"
look $TWO $B2 second_fea3 "w3cd:$W;w3cdt2:$W+$T2;w1cdt2:$W1+$T2" fea
look $ONE $A feq_apart "w1cds:$W1+split=1" feq
look $TWO $B2 second_feq3 "w1cds:$W1+split=1;w1cdt2:$W1+$T2" feq
look $ONE $A fea_t2 "w3cdt2:$W+$T2" fea
look $ONE $A fresh "f1:head=1e-3+fm=1e-4+replay=1+$F;f1h:head=3e-3+fm=1e-4+replay=1+$F" geo,fea,feq
exit 0
