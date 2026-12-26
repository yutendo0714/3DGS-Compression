"""Where the time of E091's whole-scene measurement goes (one stream at a time, the first pieces of every stage), each part
between two synchronisations. usage: e091_scene_profile.py <checkpoint> <pieces per stage>"""
import os
import sys
import time
from collections import defaultdict

import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
from gsclab import fcgs_error_train as ET  # noqa: E402
from gsclab import fcgs_memory_train as T  # noqa: E402

torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
spent, calls = defaultdict(float), defaultdict(int)


def timed(name, fn):
    def run(*a, **k):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn(*a, **k)
        torch.cuda.synchronize()
        spent[name] += time.perf_counter() - t
        calls[name] += 1
        return out
    return run


ply = [p for p in ET.splits()["dev"] if ET.scene_id(p).startswith("23a1c81013")][0]
model, extras, heads = ET.frozen(0)
readers = ET.load_readers(sys.argv[1], ["E.net", "V.net"])
xyz, fea, count = ET.parts_of(ply, device="cpu")
whole = T.parked(ET.prepare(model, xyz.cuda(), fea.cuda()))
torch.cuda.empty_cache()
limit = int(sys.argv[2])
real_range = range


def few(lo, hi=None, step=None):                      # the first pieces of a stage
    r = real_range(lo) if hi is None else real_range(lo, hi, step or 1)
    return r[:limit] if step == ET.PIECE else r


ET.range = few
ET.Grids.build = timed("grids.build", ET.Grids.build)
ET.Grids.read = timed("grids.read", ET.Grids.read)
T.base_components = timed("FM", T.base_components)
ET.Positions.near = timed("near", ET.Positions.near)
ET.Positions.offsets = timed("offsets", ET.Positions.offsets)
ET.features = timed("features+M", ET.features)
for per in readers.values():
    for s, r in per.items():
        r.forward = timed("reader", r.forward)
ET.group_bits = timed("ideal FM, M", ET.group_bits)
ET.mixture_bits = timed("ideal E, V", ET.mixture_bits)
ET.group_lists = timed("lists E, V", ET.group_lists)
T.code_group = timed("code M", T.code_group)
ET.encode_mixed_chunks = timed("code E, V", ET.encode_mixed_chunks)
for s in ET.STREAMS:
    spent.clear(), calls.clear()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = ET.stream_bits(model, extras[s], heads[s], readers, T.stream_view(whole, s), s, ["M", "E.net", "V.net"])
    torch.cuda.synchronize()
    total = time.perf_counter() - t0
    pieces = calls["FM"]
    print(f"{s}: {out['rows']} rows; {pieces} pieces in {total:.1f} s ({1000 * total / pieces:.0f} ms a piece): "
          + ", ".join(f"{k} {1000 * v / pieces:.0f} ms ({calls[k] / pieces:.0f})" for k, v in sorted(spent.items(), key=lambda t: -t[1]))
          + f", rest {1000 * (total - sum(spent.values())) / pieces:.0f} ms", flush=True)
