#!/usr/bin/env bash
# As run on 2026-12-25 18:19-, from this session's scratch folder: S and D no longer exist, store_wt held the repository
# (20bc3f0) with gsclab.exact_resume and the changed fcgs_geo_train, launch and tests of the commit that adds this file.
# The exact resume on real scenes: the repository's trainer, the new one in one go, and the new one killed after step 330
# (saves every 100 steps) and started again. 1 GB, one process at a time, only if gpuroom says it fits.
S=/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad
R=/workspace/3DGS-Compression; D=$S/geo_resume
cd $R || exit 1
.venv/bin/python -m gsclab.gpuroom --jobs scripts/train/E032.jobs.jsonl --need 1.0 || { echo "no room"; exit 1; }
echo "{\"pid\": $$, \"gb\": 1.0}" > logs/gpu_reservations/geo_resume_check.json
trap 'rm -f $R/logs/gpu_reservations/geo_resume_check.json' EXIT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
cd third_party/COSA-GS
one() {  # source folder, name, arm, steps between saves
    PYTHONPATH=$R/third_party/COSA-GS:$1 exec "$R/.venv/bin/python" $D/one.py "$D/out/$3_$2" "$3" "$4" >> "$D/$3_$2.log" 2>&1
}
for arm in "$@"; do
    rm -rf "${D:?}/out/${arm}_old" "$D/out/${arm}_new" "$D/out/${arm}_stopped" $D/${arm}_*.log
    (one $R/src old $arm 0); rc=$?; echo "[$(date -u +%T)] $arm old exit $rc"
    [ $rc = 0 ] || exit 1
    (one $S/store_wt/src new $arm 100); rc=$?; echo "[$(date -u +%T)] $arm new exit $rc"
    (one $S/store_wt/src stopped $arm 100) &
    pid=$!
    until grep -q '"iteration": 330' "$D/out/${arm}_stopped/metrics.jsonl" 2>/dev/null; do
        kill -0 $pid 2>/dev/null || break
        sleep 0.2
    done
    kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
    echo "[$(date -u +%T)] $arm killed after: $(tail -n 1 "$D/out/${arm}_stopped/metrics.jsonl" | cut -c1-40)"
    (one $S/store_wt/src stopped $arm 100); rc=$?; echo "[$(date -u +%T)] $arm second attempt exit $rc"
done
cd $R; CUDA_VISIBLE_DEVICES= .venv/bin/python $D/compare.py $D/out
