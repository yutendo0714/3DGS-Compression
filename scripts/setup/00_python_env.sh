#!/usr/bin/env bash
# Python 3.10 (pyenv) + project venv + pinned PyTorch/COSA-GS dependencies.
# COSA-GS is developed on Python 3.10 / PyTorch 2.9.1. The machine's extension
# compiler is CUDA 12.8, so the matching official cu128 wheel is used (cu130 would
# break the CUDA-extension builds: torch refuses a major-version nvcc mismatch).
# Idempotent: re-running only installs what is missing.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_VERSION="$(cat "${ROOT_DIR}/.python-version")"
export PYENV_ROOT="${PYENV_ROOT:-$HOME/.pyenv}"

if [[ ! -d "${PYENV_ROOT}" ]]; then
    git clone --depth 1 https://github.com/pyenv/pyenv.git "${PYENV_ROOT}"
fi
if [[ ! -x "${PYENV_ROOT}/versions/${PYTHON_VERSION}/bin/python" ]]; then
    MAKE_OPTS="-j$(nproc)" "${PYENV_ROOT}/bin/pyenv" install -s "${PYTHON_VERSION}"
fi

VENV="${ROOT_DIR}/.venv"
if [[ ! -x "${VENV}/bin/python" ]]; then
    "${PYENV_ROOT}/versions/${PYTHON_VERSION}/bin/python" -m venv "${VENV}"
    "${VENV}/bin/pip" install --upgrade pip setuptools wheel
fi

"${VENV}/bin/python" - <<'PY' || "${VENV}/bin/pip" install \
    torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 \
    --index-url https://download.pytorch.org/whl/cu128
import torch
assert torch.__version__ == "2.9.1+cu128", torch.__version__
PY

"${VENV}/bin/pip" install -r "${ROOT_DIR}/third_party/COSA-GS/requirements.txt"
"${VENV}/bin/pip" install -r "${ROOT_DIR}/requirements/research.txt"
"${VENV}/bin/pip" install -e "${ROOT_DIR}"

"${VENV}/bin/python" - <<'PY'
import torch
print(f"torch={torch.__version__} cuda={torch.version.cuda}")
print(f"gpu={torch.cuda.get_device_name()} capability={torch.cuda.get_device_capability()}")
PY
