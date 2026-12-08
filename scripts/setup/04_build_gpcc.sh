#!/usr/bin/env bash
# Build MPEG G-PCC's reference software (tmc3), which FCGS uses for the positions (third_party/FCGS's README:
# "Install tmc3 (for GPCC)"; gsclab.fcgs_bridge --gpcc). The source is checked out under build/ (gitignored) at a
# pinned release; CMake 4 needs -DCMAKE_POLICY_VERSION_MINIMUM=3.5 for this project (no source change).
#   bash scripts/setup/04_build_gpcc.sh     -> build/tmc13/cmake-build/tmc3/tmc3
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="${ROOT_DIR}/build/tmc13"
REF="release-v23.0-rc2"

if [[ ! -d "${SRC}/.git" ]]; then
    git clone https://github.com/MPEGGroup/mpeg-pcc-tmc13.git "${SRC}"
fi
git -C "${SRC}" checkout --detach "${REF}"
mkdir -p "${SRC}/cmake-build"
(cd "${SRC}/cmake-build" && cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    && make -j"${MAX_JOBS:-4}")
"${SRC}/cmake-build/tmc3/tmc3" --help 2>&1 | head -1
