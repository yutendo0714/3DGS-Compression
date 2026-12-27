"""Does this driver's nvmlDeviceGetComputeRunningProcesses (the call in PyTorch's out-of-memory message, with room for 8 entries of 16 bytes) write beyond the room it is given? The buffer here is much
larger and filled with a mark, so nothing is damaged. usage: nvml_overflow.py <extra small CUDA processes to start>"""
import ctypes as C, subprocess, sys, time
extra = int(sys.argv[1])
ps = [subprocess.Popen([sys.executable, "-c", "import torch, sys; torch.cuda.set_per_process_memory_fraction(0.01); x = torch.zeros(1).cuda(); print('up', flush=True); sys.stdin.read()"],
                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for _ in range(extra)]
for p in ps:
    p.stdout.readline()
lib = C.CDLL("libnvidia-ml.so.1")
assert lib.nvmlInit_v2() == 0
dev = C.c_void_p()
assert lib.nvmlDeviceGetHandleByIndex_v2(0, C.byref(dev)) == 0
MARK, ENTRY = 0xAB, 16
for name in ("nvmlDeviceGetComputeRunningProcesses", "nvmlDeviceGetComputeRunningProcesses_v3"):
    entry = 16 if not name.endswith("_v3") else 24
    for room in (64, 8, 4):
        buf = (C.c_ubyte * (64 * 24 + 64))(*([MARK] * (64 * 24 + 64)))
        size = C.c_uint(room)
        rc = getattr(lib, name)(dev, C.byref(size), buf)
        last = max([i for i, b in enumerate(buf) if b != MARK], default=-1)
        pids = [int.from_bytes(bytes(buf[i * entry: i * entry + 4]), "little") for i in range(min(room, max(size.value, 0), 64))]
        print(f"{name}: room for {room} entries ({room * entry} bytes): rc {rc}, says {size.value} processes, last byte written {last}"
              + (f" = {last + 1 - room * entry} bytes BEYOND the room" if last >= room * entry else ""), pids[:12] if rc == 0 else "")
for p in ps:
    p.stdin.close(); p.wait()
