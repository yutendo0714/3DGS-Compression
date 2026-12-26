"""MB/s of reading row files from the 9p mount: one reader against several on the same file (files not read lately)."""
import os, sys, time, threading, random
from pathlib import Path
files = sorted(Path("/workspace/3DGS-Compression/outputs/E091/rows/seed0/train").glob("*.pt"))
random.Random(int(sys.argv[1])).shuffle(files)
BLOCK = 4 << 20
def read(path, n):
    size = path.stat().st_size
    buf = bytearray(size)
    view = memoryview(buf)
    fd = os.open(path, os.O_RDONLY)
    marks = list(range(0, size, BLOCK))
    lock = threading.Lock()
    def work():
        while True:
            with lock:
                if not marks:
                    return
                at = marks.pop(0)
            end = min(at + BLOCK, size)
            while at < end:
                at += os.preadv(fd, [view[at:end]], at)
    t0 = time.time()
    ts = [threading.Thread(target=work) for _ in range(n)]
    [t.start() for t in ts]; [t.join() for t in ts]
    os.close(fd)
    return size / 1e6 / (time.time() - t0)
i = 0
for n in (1, 4, 1, 8, 1, 4):
    print(n, "readers:", round(read(files[i], n), 1), "MB/s", flush=True)
    i += 1
