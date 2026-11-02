#!/usr/bin/env bash
# Build every CUDA/C++ extension COSA-GS needs, without modifying the pinned
# submodule's tracked files.
#   1. diff-gaussian-rasterization + simple-knn (pip, into the venv)
#   2. CUTLASS at a pinned commit (third_party/cutlass, gitignored)
#   3. integer-QAT kernels (int_nn_ops): copied to build/, patched for sm_120
#      (patches/cosa-gs/0001-*), built there, and the .so is placed in the
#      submodule's gitignored build/ directory where `from .build import ...` finds it
#   4. JIT warm-up of the rANS coder and space-filling-curve extensions
#   5. exactness check of the integer GEMM against int64 CPU matmul
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${ROOT_DIR}/.venv/bin/python"
COSA="${ROOT_DIR}/third_party/COSA-GS"
CUTLASS_DIR="${ROOT_DIR}/third_party/cutlass"
CUTLASS_REF="v4.8.1"   # latest stable CUTLASS release (2026-10-20)
export MAX_JOBS="${MAX_JOBS:-$(nproc)}"

git -C "${ROOT_DIR}" submodule update --init --recursive

"${PY}" -c "import diff_gaussian_rasterization, simple_knn._C" 2>/dev/null || \
    "${ROOT_DIR}/.venv/bin/pip" install --no-build-isolation \
        "${COSA}/submodules/diff-gaussian-rasterization" "${COSA}/submodules/simple-knn"

if [[ ! -d "${CUTLASS_DIR}/.git" ]]; then
    git clone --filter=blob:none https://github.com/NVIDIA/cutlass.git "${CUTLASS_DIR}"
fi
git -C "${CUTLASS_DIR}" fetch --tags --quiet
git -C "${CUTLASS_DIR}" checkout --detach "${CUTLASS_REF}"

SO_DIR="${COSA}/scaffold_codec_int/int_nn_ops/build"
if ! ls "${SO_DIR}"/int_nn_ops_ext*.so >/dev/null 2>&1; then
    BUILD="${ROOT_DIR}/build/int_nn_ops"
    rm -rf "${BUILD}"
    mkdir -p "${ROOT_DIR}/build"
    cp -r "${COSA}/scaffold_codec_int/int_nn_ops" "${BUILD}"
    rm -rf "${BUILD}/build"
    (cd "${BUILD}" && patch -p3 < "${ROOT_DIR}/patches/cosa-gs/0001-int-nn-ops-sm120-uses-sm80-tensorop.patch")
    (cd "${BUILD}" && CUTLASS_HOME="${CUTLASS_DIR}" "${PY}" setup.py build)
    mkdir -p "${SO_DIR}"
    cp "${BUILD}"/build/int_nn_ops_ext*.so "${SO_DIR}/"
    touch "${SO_DIR}/__init__.py"
fi

cd "${COSA}"
"${PY}" - <<'PY'
import torch
from scaffold_codec import rans_coder, space_filling_curves  # JIT builds on first import
from scaffold_codec_int.int_nn_ops.cuda_ops import int_nn_ops_ext

torch.manual_seed(0)
for m, k, n in [(1000, 24, 24), (4097, 28, 48), (777, 32, 64), (12345, 25, 2), (64, 7, 3)]:
    a = torch.randint(-127, 128, (m, k), dtype=torch.int8)
    b = torch.randint(-127, 128, (n, k), dtype=torch.int8)
    c = torch.randint(-10000, 10000, (n,), dtype=torch.int32)
    expected = (a.long() @ b.long().T + c.long()).int()
    out = torch.empty((m, n), dtype=torch.int32, device="cuda")
    int_nn_ops_ext.cutlass_gemm_int8(a.cuda(), b.cuda(), c.cuda(), out)
    assert torch.equal(out.cpu(), expected), (m, k, n)
print("extensions OK: rans_coder, space_filling_curves, int_nn_ops (int8 GEMM exact)")
PY
git -C "${COSA}" status --short | grep -q . && { echo "COSA-GS submodule is dirty" >&2; exit 1; }
echo "COSA-GS submodule clean at $(git -C "${COSA}" rev-parse --short HEAD)"
