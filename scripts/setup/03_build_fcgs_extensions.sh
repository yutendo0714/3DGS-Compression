#!/usr/bin/env bash
# Build the CUDA extensions FCGS needs (third_party/FCGS: the dictionary theme's codec with a shared latent space,
# docs/RESEARCH_PLAN.md §7, 2026-12-07), without modifying the pinned submodule's tracked files:
#   gridencoder, gridcreater, freqencoder: copied to build/fcgs/, patched for C++17 (PyTorch 2 needs it:
#   patches/fcgs/0001-*), installed into the venv; the CUDA arithmetic coder likewise (unpatched).
# diff-gaussian-rasterization and simple-knn are COSA's builds, already in the venv (01_build_extensions.sh).
# G-PCC (tmc3) is not built: the theme's comparisons code the positions the same way in every arm.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${ROOT_DIR}/.venv/bin/python"
FCGS="${ROOT_DIR}/third_party/FCGS"
BUILD="${ROOT_DIR}/build/fcgs"
NAMES=(gridencoder gridcreater freqencoder arithmetic)
export MAX_JOBS="${MAX_JOBS:-4}"

git -C "${ROOT_DIR}" submodule update --init third_party/FCGS
rm -rf "${BUILD}"
mkdir -p "${BUILD}"
for name in "${NAMES[@]}"; do
    cp -r "${FCGS}/submodules/${name}" "${BUILD}/${name}"
    rm -rf "${BUILD}/${name}/__pycache__" "${BUILD}/${name}/build"
done
(cd "${BUILD}" && patch -p1 < "${ROOT_DIR}/patches/fcgs/0001-extensions-cxx17-for-torch2.patch")
for name in "${NAMES[@]}"; do
    (cd "${BUILD}/${name}" && "${ROOT_DIR}/.venv/bin/pip" install --no-build-isolation .)
done

"${PY}" -c "import torch, _gridencoder, _gridcreater, _freqencoder, arithmetic; print('FCGS extensions OK')"
git -C "${FCGS}" status --short | grep -q . && { echo "FCGS submodule is dirty" >&2; exit 1; }
echo "FCGS submodule clean at $(git -C "${FCGS}" rev-parse --short HEAD)"
