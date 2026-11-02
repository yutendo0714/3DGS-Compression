#!/usr/bin/env bash
# data/<dataset>/<scene> -> /datasets/... (machine-specific, gitignored).
# Layout matches what COSA-GS expects: <scene>/images + <scene>/sparse/0.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="${ROOT_DIR}/data"
mkdir -p "${DATA}"

link() {
    local target="$1" name="$2"
    [[ -d "${target}" ]] || { echo "missing dataset: ${target}" >&2; exit 1; }
    ln -sfn "${target}" "${DATA}/${name}"
    echo "data/${name} -> ${target}"
}

link /datasets/mipnerf360            mipnerf360
link /datasets/hacpp_data/blending   deep_blending
link /datasets/hacpp_data/tandt      tandt
link /datasets/DL3DV                 dl3dv
