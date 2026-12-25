#!/usr/bin/env bash
# the full round-trip probe (codec_roundtrip_probe.py: 30,000 Gaussians a part, 1.8 GiB cap)
S=$(cd "$(dirname "$0")" && pwd); O=${1:?folder for the output}; mkdir -p "$O"
export PYTHONPATH=/workspace/3DGS-Compression/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
exec /workspace/3DGS-Compression/.venv/bin/python $S/codec_roundtrip_probe.py "$O/codec_roundtrip.json" "$O/work" > "$O/codec_roundtrip.log" 2>&1 < /dev/null
