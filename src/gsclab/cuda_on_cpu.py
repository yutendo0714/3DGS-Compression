"""A hand-written CUDA kernel run on the processor, for tests: compiled by g++ with the few words of CUDA's language that this project's kernels use (cuda_on_cpu.h), its threads one after another. Called as
torch.cuda._compile_kernel's kernels are, with tensors of the processor; slow (a block of 256 threads that wait for each other a thousand times takes about a tenth of a second)."""
from __future__ import annotations

import ctypes
import hashlib
import subprocess
import tempfile
from functools import cache
from pathlib import Path

HEADER = Path(__file__).with_name("cuda_on_cpu.h")


@cache
def compiled(source: str, name: str):
    text = f"{HEADER.read_text()}\n{source}\nRUN_ON_CPU({name})\n"
    folder = Path(tempfile.gettempdir()) / f"gsclab_kernel_{hashlib.sha256(text.encode()).hexdigest()[:16]}"
    folder.mkdir(exist_ok=True)
    if not (folder / "k.so").exists():
        (folder / "k.cpp").write_text(text)
        subprocess.run(["g++", "-std=c++17", "-O2", "-ffp-contract=off", "-shared", "-fPIC", "-w", "-o", str(folder / "k.tmp"), str(folder / "k.cpp")], check=True)
        (folder / "k.tmp").replace(folder / "k.so")
    code = ctypes.CDLL(str(folder / "k.so")).run_on_cpu
    code.restype = ctypes.c_int

    def run(grid=(1, 1, 1), block=(1, 1, 1), args=(), shared_mem: int = 0) -> None:
        kept = [ctypes.c_float(a) if isinstance(a, float) else ctypes.c_int(a) if isinstance(a, int) else ctypes.c_void_p(a.data_ptr()) for a in args]
        assert not any(getattr(a, "is_cuda", False) for a in args), "tensors of the card"
        pointers = (ctypes.c_void_p * len(kept))(*[ctypes.addressof(a) for a in kept])
        if code(pointers, (ctypes.c_int * 6)(*grid, *block)):
            raise RuntimeError(f"{name}: its threads wait for each other for ever")

    return run
