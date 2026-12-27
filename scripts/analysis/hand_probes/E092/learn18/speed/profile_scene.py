"""profile_scene.py <out prefix> <module args...>: gsclab.fcgs_final under cProfile (the main thread's wall time per function; the waits for the card show up in the calls that wait)."""
import cProfile, io, pstats, sys, time
sys.path.insert(0, "/workspace/3DGS-Compression/src")
import torch
from gsclab import fcgs_final as FN

prefix, args = sys.argv[1], sys.argv[2:]
pr = cProfile.Profile()
t = time.time()
pr.enable()
try:
    rc = FN.main(args)
finally:
    pr.disable()
    pr.dump_stats(prefix + ".prof")
    for key, n in (("tottime", 45), ("cumulative", 90)):
        out = io.StringIO()
        pstats.Stats(pr, stream=out).sort_stats(key).print_stats(n)
        open(f"{prefix}_{key}.txt", "w").write(out.getvalue())
    print("wall", round(time.time() - t, 1), "s", flush=True)
