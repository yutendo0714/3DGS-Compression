#!/usr/bin/env bash
# The official 3DGS pretrained models (Kerbl et al. 2023; the 3DGS repository's README links them): models.zip,
# 13 scenes (Mip-NeRF 360's 9, Tanks and Temples' train and truck, Deep Blending's drjohnson and playroom), the
# 3DGS inputs of the final evaluation beyond DL3DV (FCGS reports on these scenes and does not distribute its
# inputs). Fetched with the user's approval of 2026-12-20. The images of these scenes are already in /datasets,
# checked against their official archives on 2026-11-02 (docs/DATASETS.md).
#
# The archive goes to a new directory of its own (downloaded files are untrusted: nothing in it is run; Python reads
# it with -I from scripts outside it). The download resumes where it stopped (curl -C -) until the archive has the
# server's size; then its SHA-256. Extraction and checks: scripts/data/extract_3dgs_pretrained.py.
#   scripts/train/tmux_run.sh dl3dgs scripts/data/fetch_3dgs_pretrained.sh
set -uo pipefail
URL=https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/pretrained/models.zip
SIZE=14660630999                 # Content-Length on 2026-12-19 and 2026-12-20 (Last-Modified 2023-07-05 22:10:27 GMT)
DIR=/datasets/3DGS-pretrained/_archives
ZIP=${DIR}/models.zip
mkdir -p "${DIR}"
for attempt in $(seq 1 20); do
    have=$(stat -c %s "${ZIP}" 2>/dev/null || echo 0)
    [[ ${have} -eq ${SIZE} ]] && break
    if [[ ${have} -gt ${SIZE} ]]; then
        echo "[$(date -u +%FT%T)] ${ZIP} is larger than the server's file (${have} > ${SIZE}): stopping"
        exit 1
    fi
    echo "[$(date -u +%FT%T)] attempt ${attempt}: from byte ${have}"
    nice -n 19 curl -sS --fail --connect-timeout 60 --speed-time 300 --speed-limit 1024 -C - -o "${ZIP}" \
        -w "[curl] http %{http_code}, %{size_download} bytes in %{time_total} s (%{speed_download} B/s)\n" "${URL}"
    rc=$?
    echo "[$(date -u +%FT%T)] curl exit ${rc}"
    [[ ${rc} -eq 0 ]] || sleep 60
done
have=$(stat -c %s "${ZIP}" 2>/dev/null || echo 0)
if [[ ${have} -ne ${SIZE} ]]; then
    echo "[$(date -u +%FT%T)] ${ZIP}: ${have} bytes, not ${SIZE}: stopping"
    exit 1
fi
echo "[$(date -u +%FT%T)] ${ZIP}: ${SIZE} bytes; sha256:"
nice -n 19 sha256sum "${ZIP}" | tee "${ZIP}.sha256"
echo "[$(date -u +%FT%T)] 3DGS pretrained models fetched"
