#!/usr/bin/env bash
# round200_step.sh: the codec step of E093's queue as it will run there (encode in one process, decode in another, compare), with probe 18's +T head
set -u
cd /workspace/3DGS-Compression
OUT=outputs/E092/_quick18/full; mkdir -p $OUT
CK=$(pwd)/outputs/E092/_refined/L_4800/checkpoint.pt
ARM="E092:R.EPADKGL.att+T@head=1e-3+fm=1e-4+const=10+decay=300+ramp=64+mean=1+white=1+thin=262144+geo:thin=524288"
PLY=$(CUDA_VISIBLE_DEVICES= .venv/bin/python -c "from gsclab.fcgs_train import splits; print(splits()['dev'][0])")
if [[ ! -f $OUT/written ]]; then
    t=$(date +%s); .venv/bin/python -W ignore -m gsclab.fcgs_quick_codec encode "$PLY" $OUT/scene.bin --arm "$ARM" --checkpoint "$CK" --rows 200000 --parts 1 > $OUT/encode.log 2>&1; rc=$?
    tail -n 2 $OUT/encode.log | cut -c1-600; echo "encode rc $rc, $(( $(date +%s) - t )) s"; [[ $rc -eq 0 ]] || exit $rc
    date -u +%FT%T > $OUT/written
fi
t=$(date +%s); .venv/bin/python -W ignore -m gsclab.fcgs_quick_codec decode $OUT/scene.bin $OUT/decoded.pt --checkpoint "$CK" > $OUT/decode.log 2>&1; rc=$?
tail -n 2 $OUT/decode.log | cut -c1-600; echo "decode rc $rc, $(( $(date +%s) - t )) s"; [[ $rc -eq 0 ]] || exit $rc
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.fcgs_codec check $OUT/scene.bin $OUT/decoded.pt | cut -c1-900; rc=${PIPESTATUS[0]}; echo "check rc $rc"; exit $rc
