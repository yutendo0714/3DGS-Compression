"""Rows as e103_rows_seen.py makes them (drawn by what their colours count in the pictures), with three sets of neighbours at every rate (E103, a look before its note):

    0  the nearest of all rows
    1  the nearest rows of the feq path: there the colours are all but exact, their view-dependent part too
    2  the nearest rows at least half as large: the few Gaussians that make most of a picture are large ones, and the rows nearest to them are mostly small

A view-dependent colour is learnt only where the training views look from; elsewhere its coefficients are arbitrary. So a row keeps what it counts in each view (`counts` [n, V], their sum is `seen`)
and the views' centres (`eyes` [V, 3]): the error of a correction is read in the colours that the views see, not in the coefficients.

    e103_rows_sets.py <out folder> <train|dev> <scenes at most> <draws a scene> [<most million Gaussians a scene> [<views a scene> [<first scene> [<of every>]]]]        needs 4 GB of the card
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from gsclab import dl3dv_imgs as di
from gsclab import fcgs_bridge as fb
from gsclab import fcgs_render as fr
from gsclab.fcgs_train import scene_id, splits

K, SETS, RATES, D = 32, 3, tuple(float(v) for v in os.environ.get("RATES", "0.0016 0.0004").split()), "cuda"


@torch.no_grad()
def decoded(model, xyz, fea):
    """(positions, decoded, own numbers, the rows of the fea path), in the decoder's order, on the CPU."""
    from model.gpcc_utils import sorted_orig_voxels

    parts = []
    for a in range(0, len(xyz), fb.STEP):
        x, f = xyz[a: a + fb.STEP].to(D), fea[a: a + fb.STEP].to(D)
        pos, dec, mask = fr.reconstruct(model, x, f)
        x, f = sorted_orig_voxels(x, f)
        torch.manual_seed(1)
        order = torch.randperm(len(x))
        assert torch.equal(x[order], pos)
        parts.append((pos.cpu(), dec.cpu(), f[order].cpu(), mask.cpu()))
        del x, f, pos, dec, mask, order
    return tuple(torch.cat(v) for v in zip(*parts))


def counted(pos, geo, ply, k: int, many: int) -> tuple[torch.Tensor, torch.Tensor]:
    """([N, V], [V, 3]): what an error of a row's colour counts in each view (their sum over the views is 1 on average), and where the views look from. The squared slope of a picture whose pixels
    have random signs has the sum over pixels of w^2 as its mean."""
    views = fr.views(di.scene_dir(ply.parents[3].name, scene_id(ply)), "train")
    views = views[:: max(1, len(views) // many)][: many]
    pos, geo = pos.to(D), geo.to(D)
    seen, eyes, gen = torch.empty(len(pos), len(views)), torch.stack([fr.matrices(v, "cpu")[2] for v in views]), torch.Generator(D).manual_seed(k)
    for j, v in enumerate(views):
        dc = torch.zeros(len(pos), 48, device=D, requires_grad=True)
        picture = fr.render(pos, geo, v, dc)
        sign = torch.randint(0, 2, picture.shape, generator=gen, device=D).float() * 2 - 1
        seen[:, j] = torch.autograd.grad((picture * sign).sum(), dc)[0][:, :3].pow(2).mean(1).cpu()
    return seen / seen.sum(1).double().mean().float(), eyes


def nearest(points: np.ndarray, among: np.ndarray, rows: np.ndarray, workers: int = 3):
    """The K nearest of `among` (row numbers) for each of `rows`, itself left out: [n, K] row numbers and distances. Where there are too few, the last one stands again."""
    if len(among) < K + 1:
        among = np.resize(among, K + 1)
    tree, nears, fars = cKDTree(points[among]), np.empty((len(rows), K), np.int32), np.empty((len(rows), K), np.float32)
    for i in range(0, len(rows), 50000):                                # (in pieces: the tree answers with 16 bytes a neighbour)
        row = rows[i: i + 50000]
        far, at = tree.query(points[row], k=K + 1, workers=workers)
        near = among[at]
        self_ = near == row[:, None]
        self_[~self_.any(1), -1] = True                                 # (not among them, or twins at one place: the farthest goes)
        self_ &= np.cumsum(self_, 1) == 1
        nears[i: i + 50000], fars[i: i + 50000] = near[~self_].reshape(len(row), K), far[~self_].reshape(len(row), K)
    return nears, fars


def sets(points: np.ndarray, size: np.ndarray, feq: np.ndarray, rows: np.ndarray, first=None):
    """[n, SETS * K] row numbers and distances. size: the binary logarithm of a row's largest scale; first: set 0, where it is known."""
    near, far = [None] * SETS, [None] * SETS
    near[0], far[0] = first or nearest(points, np.arange(len(points)), rows)
    near[1], far[1] = nearest(points, np.nonzero(feq)[0], rows)
    near[2], far[2] = np.empty_like(near[0]), np.empty_like(far[0])
    of = np.floor(size[rows]).astype(int)
    for c in np.unique(of):
        here = np.nonzero(of == c)[0]
        near[2][here], far[2][here] = nearest(points, np.nonzero(size >= c - 1)[0], rows[here])
    return np.concatenate(near, 1), np.concatenate(far, 1)


def main():
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    out, split, most, n = Path(sys.argv[1]) / sys.argv[2], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    limit, many, first, every = (float(sys.argv[5]) if len(sys.argv) > 5 else 1.0), *(int(sys.argv[i]) if len(sys.argv) > i else v for i, v in ((6, 48), (7, 0), (8, 1)))
    out.mkdir(parents=True, exist_ok=True)
    models = {lam: fb.codec(lam) for lam in RATES}
    plys = [p for p in sorted(splits()[split], key=scene_id) if p.stat().st_size < limit * 248e6][: most]
    print(f"{len(plys)} scenes", flush=True)
    for k, ply in list(enumerate(plys))[first:: every]:
        file = out / f"{scene_id(ply)[:12]}.pt"
        if file.exists():
            continue
        t0 = time.time()
        xyz, fea = fb.read_gaussians_cpu(ply)
        t1 = time.time()
        rec, pick, nearest_of_all = {"K": K, "sets": SETS}, None, None
        for lam in RATES:
            pos, dec, own, mask = decoded(models[lam], xyz, fea)
            if pick is None:
                views, eyes = counted(pos, own[:, 48:], ply, k, many)
                w = views.sum(1).double().numpy()
                t2 = time.time()
                p = 0.5 * w / w.sum() + 0.4 * np.sqrt(w) / np.sqrt(w).sum() + 0.1 / len(w)
                pick, times = np.unique(np.random.default_rng([103, k]).choice(len(w), n, p=p / p.sum()), return_counts=True)
                often = torch.from_numpy(times / p[pick] / n / len(w)).float()
                rec |= {"gaussians": len(pos), "seen": often * torch.from_numpy(w[pick]).float(), "counts": often[:, None] * views[torch.from_numpy(pick)], "eyes": eyes}    # (sum of seen: 1)
                del views
                points = pos.numpy()
                nearest_of_all = nearest(points, np.arange(len(points)), pick)
            near, far = sets(points, dec[:, 49:52].max(1).values.numpy() / np.log(2), ~mask.numpy(), pick, nearest_of_all)
            who, places = np.unique(np.concatenate([pick, near.ravel()]), return_inverse=True)
            places, who = torch.from_numpy(places).int(), torch.from_numpy(who)
            rec[lam] = {"at": places[: len(pick)].clone(), "near": places[len(pick):].view(len(pick), -1).clone(), "far": torch.from_numpy(far).float(), "pos": pos[who], "dec": dec[who].half(),
                        "fea": mask[who], "own": own[torch.from_numpy(pick)].half()}
            del pos, dec, own, mask, near, far
        torch.save(rec, file.with_suffix(".tmp"))
        file.with_suffix(".tmp").replace(file)
        seen = rec["seen"]
        print(f"{file.name} {len(xyz)}: read {t1 - t0:.1f} s, counted {t2 - t1:.1f} s, in all {time.time() - t0:.1f} s; {len(pick)} rows of {n} draws, "
              f"{[len(rec[lam]['pos']) for lam in RATES]} with their neighbours, {file.stat().st_size / 1e6:.0f} MB; "
              f"on the fea path, counted: {[round((rec[lam]['fea'][rec[lam]['at'].long()].float() * seen).sum().item() / seen.sum().item(), 3) for lam in RATES]}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
