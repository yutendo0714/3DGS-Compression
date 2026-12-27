#!/bin/bash
# lane10.sh <arm>: lane7d.sh's looks with probe 18's head on the first part of dev's first scene, by a look that keeps its state (look10.py) and in less memory. First a check: a look that was
# stopped after the change of stage and went on gives the numbers of one that was not.
S=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
cd /workspace/3DGS-Compression
ARM=$1; CAP=1.55; CK=outputs/E092/_refined/L_4800/checkpoint.pt; PARTS=outputs/E092/_parts18; OUT=$S/learn18; export MOMENTS=$OUT DICT=$OUT EVERY=1 RAW=0
look() { .venv/bin/python -W ignore $S/learn/look10.py $CAP $CK $ARM $PARTS $OUT/$1.json "$2" ${3:-1000000} ${4:-fea,feq,geo}; }
B="head=1e-3+fm=1e-4+ramp=64+mean=1"
W="head=3e-3+fm=3e-4+const=3.33+decay=300+mean=1+white=0.03+ramp=64"
W1="head=1e-3+fm=1e-4+const=10+decay=300+mean=1+white=0.03+ramp=64"
if [ ! -f $OUT/check_same ]; then
  V="a:$W+split=1;b:head=1e-3+fm=1e-4+mean=1+fresh=1+replay=1"
  look check_whole "$V" 10 feq || exit $?
  if [ ! -f $OUT/check_stopped.json ]; then
    STOP=8 look check_stopped "$V" 10 feq; rc=$?
    [ $rc -eq 3 ] || [ $rc -eq 0 ] || exit $rc
    look check_stopped "$V" 10 feq || exit $?
  fi
  python3 - $OUT/check_whole.json $OUT/check_stopped.json <<'PY' || exit 1
import json, sys
a, b = (next(iter(json.load(open(p)).values()))["feq"] for p in sys.argv[1:3])
for k in ("still", "a~", "b~"):
    print(k, "files", len(a[k]), "largest difference", max(abs(x - y) for x, y in zip(a[k], b[k])), "bits; after the stop", [round(v) for v in b[k][8:]])
sys.exit(0 if all(a[k] == b[k] for k in ("still", "a~", "b~")) else 1)
PY
  touch $OUT/check_same
fi
look first_fe "r0:$B;w3cd:$W;w3cds:$W+split=1;t128:$W+thin=131072" 1000000 feq,fea || exit $?
look first_geo "r0:$B;r0s:$B+split=1;w3cds:$W+split=1;w1cds:$W1+split=1" 1000000 geo || exit $?
look fresh "f1:head=1e-3+fm=1e-4+mean=1+fresh=1+replay=1;f1h:head=3e-3+fm=1e-4+mean=1+fresh=1+replay=1" || exit $?
