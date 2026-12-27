"""steps_on.py: how many steps the learning arm takes on heldout100f and dev, for `thin` words per stream (n: a step for 1,024 rows up to n rows of a learner, then n / 1024 more for every
e-fold; 0: a step for every 1,024 rows). The split of a scene's Gaussians into fea and feq rows is dev's mean share (the held-out scenes' masks are not looked at)."""
import json, math, sys
from pathlib import Path
sys.path.insert(0, "/workspace/3DGS-Compression/src")
from gsclab.dl3dv_gs_heldout_late import plys
ROOT = Path("/workspace/3DGS-Compression")
def count(p):
    with open(p, "rb") as f:
        head = f.read(4096).split(b"end_header")[0].decode()
    return int(next(l for l in head.splitlines() if l.startswith("element vertex")).split()[-1])
cache = Path(__file__).with_name("heldout100f_sizes.json")
if cache.exists():
    sizes = json.loads(cache.read_text())
else:
    sizes = [count(p) for p in plys("heldout100f")]
    cache.write_text(json.dumps(sizes))
FEA = 0.677                                                        # dev: the share of Gaussians on the fea path
def steps(n, thin):
    return n / 1024 if not thin or n <= thin else thin / 1024 * (1 + math.log(n / thin))
print(len(sizes), "scenes", f"{sum(sizes):,}", "Gaussians, median", f"{sorted(sizes)[50]:,}", "largest", f"{max(sizes):,}")
for words in sys.argv[1:]:                                          # fea,feq,geo
    t = [int(x) for x in words.split(",")]
    per = [sum(steps(n * share, th) for n in sizes) for share, th in zip((FEA, 1 - FEA, 1.0), t)]
    # seconds a step on the shared card (the looks of 12-27): fea 0.41, feq 0.92, geo 0.19
    print(f"thin {words}: steps " + " + ".join(f"{p:,.0f}" for p in per) + f" = {sum(per):,.0f}; about {sum(p * s for p, s in zip(per, (0.41, 0.92, 0.19))) / 3600:.1f} h a seed at the looks' speed")
every4 = sizes[::4]
print(f"every fourth scene: {len(every4)} scenes, {sum(every4):,} Gaussians")
