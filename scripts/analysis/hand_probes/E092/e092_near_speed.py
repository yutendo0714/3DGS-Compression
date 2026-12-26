"""How long the card takes to find the candidates of a whole part (gsclab.fcgs_near.OnCard) and whether they are the KD-trees' (every eighth file; equal distances may be ordered
differently), on the first part of a dev scene, as a stream of geo sees it (all rows, four stages, sub-stages), with and without an earlier part of `--bank` rows.
Usage: e092_near_speed.py <scene.ply> <out.json> [--cap GB]"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData

from gsclab import fcgs_near as N
from gsclab import fcgs_scene_errors as SE
from gsclab import fcgs_scene_memory as SM
from gsclab import fcgs_sites as FS

ap = argparse.ArgumentParser()
ap.add_argument("ply")
ap.add_argument("out", type=Path)
ap.add_argument("--cap", type=float, default=1.0)
a = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(a.cap / 24)
v = PlyData.read(a.ply)["vertex"]
xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)


def frame(p: np.ndarray, like: np.ndarray) -> np.ndarray:
    """In the real space of the part `like` (fcgs_scene_errors.real_frame), on G-PCC's grid."""
    lo, hi = p.min(0), p.max(0)
    p = np.round((p - lo) / (hi - lo) * 65535) / 65535 * (hi - lo) + lo
    m, s = like.mean(0), like.std(0)
    return SE.real_frame(p, m - 3 * s, m + 3 * s)


part = xyz[:1_000_000]
order = np.random.default_rng(1).permutation(len(part))
own, earlier = frame(part, part)[order], frame(part, part)[order[::-1]] + 1e-4        # (an earlier part of the same place, a little beside it: the hardest case)
n = len(own)
cum = [0, n // 6, n // 3, 2 * n // 3, n]
files = [(k, min(k + 8192, cum[g + 1])) for g in range(4) for k in range(cum[g], cum[g + 1], 8192)]
out = {"rows": n, "files": len(files)}
for name, view in (("part alone", None), ("with an earlier part", SM.BankView(earlier, torch.zeros(n, 1, dtype=torch.int16)))):
    pos = SE.ScenePositions(SE.ReachPositions(torch.from_numpy(own), cum, SE.Reach("geo", real=True)), view)
    times = []
    for again in range(2):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t, c = time.time(), time.process_time()
        card, found = N.OnCard(pos, files, 64, "cuda"), []
        for k in range(len(files)):
            f, o = card.get()
            if again and k % 8 == 0:
                found.append((k, f, o))
        torch.cuda.synchronize()
        times.append((round(time.time() - t, 2), round(time.process_time() - c, 2)))
    differ = rows = 0
    c, t = time.process_time(), time.time()
    for k, f, o in found:
        want = pos.near(np.arange(*files[k]), 64)
        assert (f["valid"] == want["valid"]).all() and np.allclose(f["d2"], want["d2"], rtol=1e-11, atol=1e-18), k
        same = (f["i"] == want["i"]) & (f["bank"] == want["bank"]) | ~want["valid"][:, None]
        near = np.isclose(f["d2"], np.take_along_axis(want["d2"], np.arange(64)[None], 1), rtol=1e-11)
        assert near.all()
        differ, rows = differ + int((~same).sum()), rows + same.size
    out[name] = {"wall and CPU seconds, twice": times, "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3), "candidates ordered differently (equal distances)": differ,
                 "candidates compared": rows, "the trees' CPU seconds for the files compared": round(time.process_time() - c, 1), "wall": round(time.time() - t, 1)}
    print(name, json.dumps(out[name]), flush=True)
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
t = time.time()
card = N.surroundings(own, "cuda")                                      # how the positions lie (the letter G)
seconds, t = round(time.time() - t, 2), time.time()
cpu = FS.sites(own)
out["surroundings"] = {"wall": seconds, "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3), "on the CPU": round(time.time() - t, 2),
                       "largest difference of the row's numbers": float((card["own"].float() - cpu["own"].float()).abs().max()),
                       "rows with a number off by more than 0.01": int(((card["own"].float() - cpu["own"].float()).abs() > 0.01).any(1).sum())}
print("surroundings", json.dumps(out["surroundings"]), flush=True)
a.out.write_text(json.dumps(out, indent=1))
