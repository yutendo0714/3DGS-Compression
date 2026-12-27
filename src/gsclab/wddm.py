"""What Windows' video memory manager says about the card, asked from inside WSL without nvidia-smi.

Why not nvidia-smi: every launch of it inside WSL leaves 13 to 42 allocations in Windows' NVIDIA driver that only a reboot
of Windows frees, and the driver gets slower with their number (microsoft/WSL issues 12756 and 42371). The queues' checks
launched it 10,000 to 18,000 times a day until 2026-12-25; the trainings slowed down 3 to 6 times within a boot, in step
with the number of launches rather than with the hours (scripts/analysis/hand_probes/ops/slowdown_vs_launches.py).

This asks the host through WSL's libdxcore (D3DKMTQueryVideoMemoryInfo, D3DKMTQueryStatistics): no NVIDIA library, no CUDA
context, no memory of the card. The bytes resident in the card's own segment are nvidia-smi's memory.used plus a constant
14.5 MB (79 pairs over 40 s on 2026-12-25 while the use moved between 14.8 and 19.2 GB; both from one process each).
"""
import ctypes as C
import struct
import time

GB = 2.0 ** 30
TIMEOUT = 0x102                                 # STATUS_TIMEOUT: a busy driver did not answer in time (2026-12-27 08:26, to a guard's question)


class Luid(C.Structure):
    _fields_ = [("low", C.c_uint32), ("high", C.c_int32)]


class AdapterInfo(C.Structure):
    _fields_ = [("handle", C.c_uint32), ("luid", Luid), ("sources", C.c_uint32), ("precise", C.c_uint32)]


class EnumAdapters2(C.Structure):
    _fields_ = [("count", C.c_uint32), ("adapters", C.POINTER(AdapterInfo))]


class MemoryInfo(C.Structure):
    _fields_ = [("process", C.c_void_p), ("adapter", C.c_uint32), ("group", C.c_uint32), ("budget", C.c_uint64),
                ("usage", C.c_uint64), ("reservation", C.c_uint64), ("available", C.c_uint64), ("physical", C.c_uint32)]


class Statistics(C.Structure):
    _fields_ = [("type", C.c_uint32), ("luid", Luid), ("process", C.c_void_p), ("result", C.c_ubyte * 0x308),
                ("query", C.c_uint32 * 2)]


assert C.sizeof(Statistics) == 0x328


class Card:
    """The discrete card: the adapter with both its own memory and a budget in the machine's."""

    def __init__(self):
        self.lib = C.CDLL("libdxcore.so")
        count = EnumAdapters2(0, None)
        self._ok(self.lib.D3DKMTEnumAdapters2(C.byref(count)))
        found = (AdapterInfo * count.count)()                       # room for more than there are
        filled = EnumAdapters2(count.count, found)
        self._ok(self.lib.D3DKMTEnumAdapters2(C.byref(filled)))
        self.adapter = max((a for a in found[: filled.count] if self._budget(a.handle, 1) > 0),
                           key=lambda a: self._budget(a.handle, 0))
        limits = {i: self.segment(i) for i in range(self._segments())}
        self.own = max((i for i, s in limits.items() if not s["aperture"]), key=lambda i: limits[i]["limit"])

    @staticmethod
    def _ok(status: int):
        if status & 0xFFFFFFFF:
            raise OSError(f"D3DKMT status {status & 0xFFFFFFFF:#x}")

    def _asked(self, call, question, waits=(0.2, 1.0, 3.0)):
        """The answer to a question that changes nothing, asked again while the driver does not answer in time."""
        status = call(C.byref(question))
        for wait in waits:
            if status & 0xFFFFFFFF != TIMEOUT:
                break
            time.sleep(wait)
            status = call(C.byref(question))
        self._ok(status)
        return question

    def _budget(self, handle: int, group: int) -> float:
        m = MemoryInfo(None, handle, group, 0, 0, 0, 0, 0)
        return self._asked(self.lib.D3DKMTQueryVideoMemoryInfo, m).budget / GB

    def budget(self) -> float:
        """GiB of the card Windows lets this process keep now."""
        return self._budget(self.adapter.handle, 0)

    def _query(self, kind: int, sub: int = 0) -> bytes:
        s = Statistics()
        s.type, s.luid = kind, self.adapter.luid
        s.query[0] = sub
        return bytes(self._asked(self.lib.D3DKMTQueryStatistics, s).result)

    def _segments(self) -> int:
        return struct.unpack("<I", self._query(0)[:4])[0]

    def segment(self, i: int) -> dict:
        """GiB of memory segment `i`: its limit, committed, resident, evicted since the driver started; `own` is the card's."""
        limit, committed, resident, evicted, allocations, there, aperture = struct.unpack("<4Q3I", self._query(3, i)[:44])
        return {"limit": limit / GB, "committed": committed / GB, "resident": resident / GB, "evicted": evicted / GB,
                "allocations": allocations, "aperture": aperture}


def in_use() -> float | None:
    """GiB in use on the card, by all processes of the machine; None where the host cannot be asked this way (no WSL, or an
    answer that makes no sense): the caller then asks nvidia-smi."""
    try:
        card = Card()
        s = card.segment(card.own)
    except Exception:                       # no library, no symbol, a refusal, no such card: all mean "not this way"
        return None
    return s["resident"] if 0.0 < s["resident"] <= s["limit"] else None
