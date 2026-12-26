"""A look before E091's hand probe 15: how much of the difference between a geometry row's symbols and its candidates' do the decoded
positions explain? CPU only; from memory R's row files (near in the scene) of training scenes and the PLYs.

Per file the drawn geo rows and their 64 candidates are found again (checked against the file's distances). Of every row and candidate:
six log lengths (distance to the 4th and the 16th neighbour, 3DGS's initial scale, the square roots of the three eigenvalues of the 16
nearest's covariance) and the normal. Printed per channel, over the 16 nearest candidates: the variance of x - v_k (steps^2), the share
of it that a linear function of the six length differences takes away (fitted on half of the rows, measured on the other half), the same
for FM's error z of the row given the 16's mean error, and how the squared difference varies with the likeness of the normals.

Usage: python e091_layout_look.py <rows folder of R> <number of files>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_error_train as ET
from gsclab import fcgs_scene_errors as SE
from gsclab import fcgs_scene_memory as SM
from gsclab.fcgs_entropy import _groups
from gsclab.fcgs_geo import voxels
from gsclab.fcgs_train import parts_of, scene_id, splits

torch.set_num_threads(3)
NAMES = ("opacity", "scale1", "scale2", "scale3", "rot0", "rot1", "rot2", "rot3")


def sites(pts: np.ndarray, floor: float) -> tuple:
    """(six log lengths [n, 6], normals [n, 3]) of every position."""
    dist, idx = cKDTree(pts).query(pts, k=17, workers=4)
    dist, idx = dist[:, 1:], idx[:, 1:]
    nb = pts[idx]
    nb = nb - nb.mean(1, keepdims=True)
    ev, vec = np.linalg.eigh(np.einsum("nki,nkj->nij", nb, nb) / 16)
    size = np.concatenate([np.log(np.maximum(dist[:, [3, 15]], floor)), 0.5 * np.log(np.maximum((dist[:, :3] ** 2).mean(1, keepdims=True), floor ** 2)),
                           0.5 * np.log(np.maximum(ev, floor ** 2))], 1)
    return size, vec[:, :, 0]


def main() -> None:
    folder, n = Path(sys.argv[1]), int(sys.argv[2])
    plys = {scene_id(p): p for p in splits()["train"]}
    pairs, rows_of, normals = [], [], []
    for f in sorted(folder.glob("*.pt"))[:n]:
        t0 = time.time()
        sid, part = f.stem.rsplit("_", 1)
        part = int(part)
        rec = torch.load(f, map_location="cpu", weights_only=True, mmap=True)
        xyz, _, count = parts_of(plys[sid], "cpu")
        chosen, generator = ET.draw_of(0, sid, count)
        assert chosen == part, (chosen, part)
        world, size, normal = [], [], []
        for k in range(part + 1):
            _, pos, lo, hi = voxels(xyz[k * fb.STEP: (k + 1) * fb.STEP])
            step = float(np.min((hi.astype(np.float64) - lo.astype(np.float64)) / 65535))
            world.append(pos.astype(np.float64))
            s, v = sites(world[-1], max(step / 2, 1e-12))
            size.append(s)
            normal.append(v)
        for s in ("fea", "feq"):
            torch.randperm(rec[s]["part_rows"], generator=generator)
        m = len(world[part])
        assert m == rec["geo"]["part_rows"], (m, rec["geo"]["part_rows"])
        drawn = torch.randperm(m, generator=generator)[:8192].sort().values.numpy()
        w = torch.from_numpy(world[part]).float()
        mean, std = w.mean(0), w.std(0)
        lower, upper = (mean - 3 * std).double().numpy(), (mean + 3 * std).double().numpy()
        frame = (world[part], lower, upper)
        cum = [int(c) for c in _groups(m)]
        head = SE.Reach("geo", real=True)
        view = SM.BankView(SE.real_frame(np.concatenate(world[:part]), lower, upper), torch.zeros(sum(map(len, world[:part])), 1)) if part else None
        places = type("P", (), {"xyz": w, "sel": None})()
        pos = SE.positions(head, places, cum, view, frame)
        found = pos.near(drawn, 64)
        has = found["valid"]
        logd = np.log(np.maximum(found["d2"], 1e-30) / np.maximum(found["d2"][:, :1], 1e-30))[has]
        kept = rec["geo"]["f"]["logd"].float().numpy()[has]
        off = float(np.nanmedian(np.abs(logd - kept)))
        bank = found["bank"][has] if found.get("bank") is not None else np.zeros_like(found["i"][has], dtype=bool)
        i = found["i"][has] + np.where(bank, 0, sum(map(len, world[:part])))
        size, normal = np.concatenate(size), np.concatenate(normal)
        me = sum(map(len, world[:part])) + drawn[has]
        delta = size[me][:, None] - size[i[:, :16]]                                               # [n, 16, 6]
        cos = np.einsum("ni,nki->nk", normal[me], normal[i[:, :16]]) ** 2
        x = rec["geo"]["x"].float().numpy()[has]
        v = rec["geo"]["f"]["v"].float().numpy()[has][:, :16]
        pairs.append((x[:, None] - v, delta, cos))
        fm = rec["geo"]["f"]
        prob = torch.softmax(fm["lw"].float(), -1)
        mu = (prob * fm["m"].float()).sum(-1).numpy()[has]
        rows_of.append((x - mu, size[me] - np.median(size[me], 0), delta.mean(1), (x[:, None] - v).mean(1)))
        print(f"{f.stem[:12]} part {part} of {count}: {has.sum()} rows with candidates, distances off by {off:.1e} (median), {time.time() - t0:.0f} s", flush=True)

    def fitted(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """1 - the variance left / the variance of every column of b, given a, on the other half of the rows."""
        a = np.concatenate([a, np.ones((len(a), 1))], 1)
        half = np.random.default_rng(0).permutation(len(a))
        fit, test = half[: len(a) // 2], half[len(a) // 2:]
        w, *_ = np.linalg.lstsq(a[fit], b[fit], rcond=None)
        return 1 - ((b[test] - a[test] @ w) ** 2).mean(0) / ((b[test] - b[fit].mean(0)) ** 2).mean(0)

    d, delta, cos = (np.concatenate([p[k] for p in pairs]) for k in range(3))
    flat, flat_d = d.reshape(-1, 8), delta.reshape(-1, 6)
    keep = (np.abs(flat) < 64).all(1)
    print("over the 16 nearest candidates, per channel:", ", ".join(NAMES))
    print("variance of x - v (steps^2):", np.round(flat[keep].var(0), 2))
    print("share a linear function of the six length differences takes away:", np.round(fitted(flat_d[keep], flat[keep]), 4))
    err, own, mean_d, mean_r = (np.concatenate([r[k] for r in rows_of]) for k in range(4))
    ok = (np.abs(err) < 64).all(1)
    print("FM's error of the row given the mean difference to the 16: share taken away:", np.round(fitted(mean_r[ok], err[ok]), 4))
    print("... and with the lengths' mean differences beside it:", np.round(fitted(np.concatenate([mean_r, mean_d], 1)[ok], err[ok]), 4))
    print("... and with the row's own lengths too:", np.round(fitted(np.concatenate([mean_r, mean_d, own], 1)[ok], err[ok]), 4))
    edges = np.quantile(cos, [0, 0.2, 0.4, 0.6, 0.8, 1])
    print("mean (x - v)^2 by the likeness of the normals (fifths, least alike first):")
    sq = np.minimum(d ** 2, 64.0 ** 2)
    for a, b in zip(edges[:-1], edges[1:]):
        at = (cos >= a) & (cos <= b)
        print(f"  cos^2 {a:.2f}-{b:.2f}:", np.round(sq[at].mean(0), 2))
    size_off = np.abs(delta[..., 0])
    edges = np.quantile(size_off, [0, 0.2, 0.4, 0.6, 0.8, 1])
    print("mean (x - v)^2 by |difference of the log distance to the 4th neighbour| (fifths):")
    for a, b in zip(edges[:-1], edges[1:]):
        at = (size_off >= a) & (size_off <= b)
        print(f"  {a:.2f}-{b:.2f}:", np.round(sq[at].mean(0), 2))


if __name__ == "__main__":
    main()
