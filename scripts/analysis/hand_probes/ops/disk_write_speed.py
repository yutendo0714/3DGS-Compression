"""MB/s of writing a row file to the 9p mount: one writer against several on the same file."""
import os, time, threading
from pathlib import Path
folder = Path("/workspace/3DGS-Compression/outputs/E092/_write_speed")
folder.mkdir(parents=True, exist_ok=True)
data = memoryview(os.urandom(64 << 20) * 3)
BLOCK = 4 << 20
def write(path, n):
    size = len(data)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    marks, lock = list(range(0, size, BLOCK)), threading.Lock()
    def work():
        while True:
            with lock:
                if not marks:
                    return
                at = marks.pop(0)
            end = min(at + BLOCK, size)
            while at < end:
                at += os.pwrite(fd, data[at:end], at)
    t0 = time.time()
    ts = [threading.Thread(target=work) for _ in range(n)]
    [t.start() for t in ts]; [t.join() for t in ts]
    os.close(fd)
    took = time.time() - t0
    os.unlink(path)
    return size / 1e6 / took
for n in (1, 4, 1, 8, 1, 4):
    print(n, "writers:", round(write(folder / "x.bin", n), 1), "MB/s", flush=True)
folder.rmdir()
