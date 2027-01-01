"""Files of SPZ (Niantic's open 3DGS format, https://github.com/nianticlabs/spz), version 4, laid out byte for byte as its own writer does: what a scene costs there.

From src/cc/load-spz.cc (packGaussians, writeNgsp) and zstd-batch.cc, read on 2026-12-28 and 12-29: a header of 32 bytes; a table with two sizes a stream, compressed and plain; then one zstd frame an
attribute, each made in one call at level 12: positions (24 bits an axis, 1/4096), opacities, colours, log scales (a byte a number), rotations (32 bits), harmonics (a byte a number, of which `sh1Bits` or
`shRestBits` count; `setting` = (sh1Bits, shRestBits), (5, 4) in the format's own choice). The points stay in the .ply's order, and the axes are the .ply's (the format's converter flips signs at most).

    written(xyz, fea, setting)   the file;   read(data)   positions and attributes as the format's reader gives them (fcgs_bridge.read_gaussians_cpu's columns)

    python -m gsclab.spz_files <scene set, e.g. official/4> <settings, e.g. 6.5,5.4,4.3> <out.json>      the files' bytes, scene by scene (no file is kept)
"""
from __future__ import annotations

import ctypes
import functools
import json
import math
import os
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .spz_base import GRID, LEAST_THREE, _round, symbols

STREAMS = {"positions": 9, "alphas": 1, "colors": 3, "scales": 3, "rotations": 4, "sh": 45}               # the file's order (kAllSplatAttributes); bytes a point
MAGIC, VERSION, LEVEL, FRACTION = 0x5053474E, 4, 12, int(math.log2(GRID))
HEADER, ENTRY = struct.Struct("<IIIBBBBI12x"), struct.Struct("<QQ")
AT_ONCE = 1 << 18                                                      # points that are rounded together (in double precision)


@functools.cache
def _zstd() -> ctypes.CDLL:
    z = ctypes.CDLL("libzstd.so.1")
    for name, result, takes in (("ZSTD_compressBound", ctypes.c_size_t, [ctypes.c_size_t]), ("ZSTD_createCCtx", ctypes.c_void_p, []), ("ZSTD_freeCCtx", ctypes.c_size_t, [ctypes.c_void_p]),
                                ("ZSTD_CCtx_setParameter", ctypes.c_size_t, [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]), ("ZSTD_isError", ctypes.c_uint, [ctypes.c_size_t]),
                                ("ZSTD_compress2", ctypes.c_size_t, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]),
                                ("ZSTD_decompress", ctypes.c_size_t, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t])):
        f = getattr(z, name)
        f.restype, f.argtypes = result, takes
    return z


def compressed(x: np.ndarray) -> bytes:
    """One zstd frame, made as compressZstd makes it."""
    z, x = _zstd(), np.ascontiguousarray(x)
    out, context = np.empty(z.ZSTD_compressBound(x.nbytes), np.uint8), z.ZSTD_createCCtx()
    try:
        assert not z.ZSTD_isError(z.ZSTD_CCtx_setParameter(context, 100, LEVEL))                          # (100: ZSTD_c_compressionLevel)
        size = z.ZSTD_compress2(context, out.ctypes.data, out.nbytes, x.ctypes.data, x.nbytes)
    finally:
        z.ZSTD_freeCCtx(context)
    assert not z.ZSTD_isError(size)
    return out[:size].tobytes()


def plain(data: bytes, size: int) -> np.ndarray:
    z, out = _zstd(), np.empty(size, np.uint8)
    assert z.ZSTD_decompress(out.ctypes.data, size, data, len(data)) == size
    return out


def harmonics(x: np.ndarray, setting: tuple) -> np.ndarray:
    """quantizeSH for the 45 numbers of degrees 1 to 3: a byte each, 128 is zero."""
    step = np.where(np.arange(45) < 9, 1 << (8 - setting[0]), 1 << (8 - setting[1]))
    return np.clip((_round(x * 128).astype(np.int64) + 128 + step // 2) // step * step, 0, 255).astype(np.uint8)


def rotations(q: np.ndarray) -> np.ndarray:
    """packQuaternionSmallestThree for quaternions (w, x, y, z): which of x, y, z, w is the largest, then sign and size of the others."""
    q = q[:, [1, 2, 3, 0]].astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    big = np.abs(q).argmax(1)
    small, turned = np.take_along_axis(q, LEAST_THREE[big], 1), q[np.arange(len(q)), big] < 0
    sign, size = (small < 0) ^ turned[:, None], np.floor(511 * np.abs(small) / math.sqrt(0.5) + 0.5).astype(np.uint32)
    word = big.astype(np.uint32)
    for c in range(3):
        word = word << np.uint32(10) | sign[:, c].astype(np.uint32) << np.uint32(9) | size[:, c]
    return word


def attributes(xyz: torch.Tensor, fea: torch.Tensor, settings: list[tuple]) -> dict:
    """{stream: uint8 [n, bytes a point]}, the harmonics once a setting: {"sh": {setting: ...}}."""
    n = len(xyz)
    out = {k: np.empty((n, w), np.uint8) for k, w in STREAMS.items() if k != "sh"}
    sh = {s: np.empty((n, STREAMS["sh"]), np.uint8) for s in settings}
    for a in range(0, n, AT_ONCE):
        x, f, here = xyz[a: a + AT_ONCE].numpy(), fea[a: a + AT_ONCE].numpy(), slice(a, a + AT_ONCE)
        got = symbols(x, f)
        assert np.abs(got["at"]).max() < 1 << 23, "a position does not fit into 24 bits"
        out["positions"][here] = got["at"].astype("<i4").view(np.uint8).reshape(-1, 3, 4)[:, :, :3].reshape(-1, 9)
        out["alphas"][here], out["scales"][here] = got["geo"][:, :1] + 128, got["geo"][:, 1:4] + 128
        out["colors"][here] = got["feq"][:, :3] + 128
        out["rotations"][here] = rotations(f[:, 52:56]).astype("<u4").view(np.uint8).reshape(-1, 4)
        for s in settings:
            sh[s][here] = harmonics(f[:, 3:48], s)
    return out | {"sh": sh}


def laid_out(n: int, frames: list[bytes]) -> bytes:
    """The whole file from the streams' frames."""
    head = HEADER.pack(MAGIC, VERSION, n, 3, FRACTION, 0, len(STREAMS), HEADER.size)
    return b"".join([head, *(ENTRY.pack(len(f), n * w) for f, w in zip(frames, STREAMS.values(), strict=True)), *frames])


def written(xyz: torch.Tensor, fea: torch.Tensor, setting: tuple) -> bytes:
    got = attributes(xyz, fea, [setting])
    return laid_out(len(xyz), [compressed(got[k] if k != "sh" else got[k][setting]) for k in STREAMS])


def read(data: bytes) -> tuple[torch.Tensor, torch.Tensor]:
    """unpackGaussians for the rest of what `written` makes (the opacity's codes 0 and 255 come back finite, as spz_base.restored has them)."""
    magic, version, n, degree, fraction, flags, many, at = HEADER.unpack_from(data)
    assert (magic, version, degree, fraction, flags, many) == (MAGIC, VERSION, 3, FRACTION, 0, len(STREAMS))
    got, begin = {}, at + many * ENTRY.size
    for i, (k, width) in enumerate(STREAMS.items()):
        size, full = ENTRY.unpack_from(data, at + i * ENTRY.size)
        assert full == n * width
        got[k], begin = plain(data[begin: begin + size], full).reshape(n, width), begin + size
    assert begin == len(data)
    whole = np.zeros((n, 3, 4), np.uint8)
    whole[:, :, 1:] = got["positions"].reshape(n, 3, 3)
    xyz = (whole.reshape(-1).view("<i4").reshape(n, 3) >> 8) / GRID
    word = got["rotations"].reshape(-1).view("<u4")
    big, q = (word >> 30).astype(np.int64), np.empty((n, 4))
    small = np.stack([np.where(word >> s + 9 & 1, -1.0, 1.0) * (word >> s & 511) for s in (20, 10, 0)], 1) / 511 * math.sqrt(0.5)
    np.put_along_axis(q, LEAST_THREE[big], small, 1)
    q[np.arange(n), big] = np.sqrt(np.maximum(1 - (small ** 2).sum(1), 0))
    a = np.clip(got["alphas"] / 255, 1e-7, 1 - 1e-7)
    fea = np.concatenate([(got["colors"] / 255 - 0.5) / 0.15, (got["sh"].astype(np.float64) - 128) / 128, np.log(a / (1 - a)), got["scales"] / 16 - 10, q[:, [3, 0, 1, 2]]], 1)
    return torch.from_numpy(xyz.astype(np.float32)), torch.from_numpy(fea.astype(np.float32))


def main(argv: list[str]) -> int:
    from .fcgs_bridge import read_gaussians_cpu
    from .fcgs_without_fm import plys_of                                # (`official@5/10` too)
    from .fcgs_train import scene_id
    from .spz_restorer import SETTINGS

    names, out = argv[1].split(","), Path(argv[2])
    settings = {name: SETTINGS[float(name)] for name in names}
    found = json.loads(out.read_text()) if out.exists() else {}
    with ThreadPoolExecutor(4) as pool:                                # (the library runs outside Python's lock)
        for ply in plys_of(argv[0]):
            sid = scene_id(ply)
            if set(names) <= set(found.get(sid, {}).get("bytes", {})):
                continue
            xyz, fea = read_gaussians_cpu(ply)
            got, n = attributes(xyz, fea, list(settings.values())), len(xyz)
            del xyz, fea
            shared, sh = {k: pool.submit(compressed, v) for k, v in got.items() if k != "sh"}, {name: pool.submit(compressed, got["sh"][s]) for name, s in settings.items()}
            files = {name: laid_out(n, [f.result() for f in shared.values()] + [sh[name].result()]) for name in names}
            found[sid] = {"gaussians": n, "bytes": {name: len(f) for name, f in files.items()}, "streams": {k: len(f.result()) for k, f in shared.items()} | {f"sh {name}": len(f.result()) for name, f in sh.items()}}
            beside = out.with_suffix(f".{os.getpid()}")
            beside.write_text(json.dumps(found, indent=1))
            os.replace(beside, out)
            print(sid[:12], n, {name: round(b / n, 3) for name, b in found[sid]["bytes"].items()}, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
