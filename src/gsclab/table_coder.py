"""Small tables of integers written without loss: [cells, paths, axes, columns] numbers that are mostly 0, 1 or 2 in size and alike in size where they stand near each other (E103's changes of a network's last
layer). Every number is asked for by yes-or-no questions (more than 0? more than 1? ... negative?), each answered through an arithmetic coder with a probability that is mixed from eight views of its place: the
sizes of the numbers before it in its row, over it in its column, at its place in the cell before, its column's and its axis's own history. Nothing is trained and nothing is sent beside the codes; the
arithmetic is in whole numbers, so what one machine writes any other reads.

    write(q, group=None, kind=None) -> bytes        q: an integer array of up to four dimensions; group: the coefficient a column belongs to (its colours side by side), kind: its class, below 8
    read(b, shape, group=None, kind=None) -> array  (int32)
"""
from __future__ import annotations

import ctypes
import hashlib
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name("table_coder.cpp")


@cache
def _code():
    text = SOURCE.read_text()
    folder = Path(tempfile.gettempdir()) / f"gsclab_table_{hashlib.sha256(text.encode()).hexdigest()[:16]}"
    folder.mkdir(exist_ok=True)
    if not (folder / "k.so").exists():
        subprocess.run(["g++", "-O2", "-shared", "-fPIC", "-w", "-o", str(folder / "k.tmp"), str(SOURCE)], check=True)
        (folder / "k.tmp").replace(folder / "k.so")
    code = ctypes.CDLL(str(folder / "k.so"))
    for name in ("table_write", "table_read"):
        getattr(code, name).restype = ctypes.c_long
        getattr(code, name).argtypes = [ctypes.c_void_p, *[ctypes.c_int] * 4, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long]
    return code


def _columns(columns: int, group, kind) -> tuple:
    group = np.arange(columns) if group is None else np.asarray(group)
    kind = np.zeros(columns) if kind is None else np.asarray(kind)
    assert group.shape == kind.shape == (columns,) and (kind >= 0).all() and (kind < 8).all(), (columns, group.shape, kind.shape)
    return np.ascontiguousarray(group, np.int32), np.ascontiguousarray(kind, np.int32)


def write(q, group=None, kind=None) -> bytes:
    q = np.ascontiguousarray(q)
    assert np.issubdtype(q.dtype, np.integer) and 1 <= q.ndim <= 4 and (not q.size or abs(q.astype(np.int64)).max() < 1 << 30), (q.dtype, q.shape)
    q = np.ascontiguousarray(q, np.int32).reshape((1,) * (4 - q.ndim) + q.shape)
    if not q.size:
        return b""
    group, kind = _columns(q.shape[3], group, kind)
    room = np.empty(1024 + 10 * q.size, np.uint8)
    size = _code().table_write(q.ctypes.data, *q.shape, group.ctypes.data, kind.ctypes.data, room.ctypes.data, len(room))
    assert size >= 0, "the codes found no room"
    return room[: size].tobytes()


def read(b: bytes, shape: tuple, group=None, kind=None) -> np.ndarray:
    q = np.zeros(shape, np.int32)
    if q.size:
        four, codes = (1,) * (4 - q.ndim) + tuple(shape), np.frombuffer(b, np.uint8)
        group, kind = _columns(four[3], group, kind)
        _code().table_read(q.ctypes.data, *four, group.ctypes.data, kind.ctypes.data, codes.ctypes.data, len(codes))
    return q
