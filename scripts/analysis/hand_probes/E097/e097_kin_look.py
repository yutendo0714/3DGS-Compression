"""A first look at a scene trained with its families on record (gsclab.family_tree; CPU): how many of a Gaussian's 64 nearest ones are its relatives (descend from the same point of the sparse
cloud), since when their lines are parted, and how alike two Gaussians are by that time and by their distance. Attributes as 3DGS keeps them, before any quantisation.

    e097_kin_look.py <run folder> [rows]"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from gsclab import fcgs_bridge as fb
from gsclab.family_tree import parted, roots

CLASSES = {"DC": slice(0, 3), "degree 1": slice(3, 12), "degree 2": slice(12, 27), "degree 3": slice(27, 48), "opacity": slice(48, 49), "scale": slice(49, 52), "rotation": slice(52, 56)}
RANKS = ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64))
TIMES = ((0, 1500), (1500, 3000), (3000, 6000), (6000, 9000), (9000, 12000), (12000, 15001))


def main() -> int:
    run, n = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    xyz, fea = (t.numpy() for t in fb.read_gaussians_cpu(run / "point_cloud" / "iteration_30000" / "point_cloud.ply"))
    t = dict(np.load(run / "family.npz"))
    who, root = t["who"], roots(t["parent"])
    assert len(who) == len(xyz)
    size = np.unique(root[who], return_counts=True)[1]
    print(f"{len(xyz)} Gaussians of {len(size)} families; a Gaussian's family has {np.average(size, weights=size):.0f} living members on the mean, {np.median(np.repeat(size, size)):.0f} at the median; "
          f"living by birth: points {100 * (t['parent'][who] < 0).mean():.1f} %, clones {100 * (t['kind'][who] == 1).mean():.1f} %, splits {100 * (t['kind'][who] == 2).mean():.1f} %")
    g = np.random.default_rng(0)
    rows = np.sort(g.choice(len(xyz), min(n, len(xyz)), replace=False))
    d, i = cKDTree(xyz).query(xyz[rows], k=65, workers=4)
    d, i = d[:, 1:], i[:, 1:]                                            # (itself first; with equal positions another may stand there: then it is one of its own 64 and counted as "itself" below)
    since = parted(t["parent"], t["birth"], np.repeat(who[rows][:, None], 64, 1), who[i])
    itself = since == np.iinfo(np.int64).max
    kin = (since >= 0) & ~itself
    print(f"relatives among the 64 nearest: {100 * kin.mean():.1f} %; by rank: " + ", ".join(f"{a + 1}-{b}: {100 * kin[:, a:b].mean():.1f} %" for a, b in RANKS)
          + f"; Gaussians without any: {100 * (~kin.any(1)).mean():.1f} %")
    print("their lines are parted since step: " + ", ".join(f"{a}-{b}: {100 * ((since >= a) & (since < b) & kin).sum() / kin.sum():.1f} %" for a, b in TIMES))
    dev = np.median(np.abs(fea - np.median(fea, 0)), 0) + 1e-9           # an attribute's own spread in the scene
    gap = np.abs(fea[rows][:, None] - fea[i]) / dev                      # [n, 64, 56]
    other = np.abs(fea[rows] - fea[g.permutation(rows)]) / dev           # any two of the scene
    near = d / np.median(d[:, 0])                                        # in the scene's median distance to the nearest one
    cuts = np.quantile(near, (0, 0.05, 0.2, 0.5, 1))
    print("median |difference| of two Gaussians, a tenth of which any two of the scene have 10 (rows: relatives by the time since which they are parted, no relatives; columns: by distance, near to far)")
    for name, sl in CLASSES.items():
        whole = np.median(other[:, sl])
        print(f"  {name}")
        for label, m in [(f"parted {a:5}-{b:5}", (since >= a) & (since < b) & kin) for a, b in TIMES] + [("no relatives      ", since < 0)]:
            cells = []
            for a, b in zip(cuts, cuts[1:]):
                c = m & (near >= a) & (near <= b)
                cells.append(f"{10 * np.median(gap[c][:, sl]) / whole:5.2f}" if c.sum() >= 200 else "    -")
            print(f"    {label}: " + " ".join(cells) + f"   ({100 * m.mean():.1f} % of the pairs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
