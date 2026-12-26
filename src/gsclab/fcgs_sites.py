"""What the decoded positions say to the heads that read the rows decoded before (E091's hand probe 15). FCGS codes a part's positions first
(G-PCC, losslessly), so how the Gaussians lie around a row, and around each of its candidates, is known before the first symbol. Two cues per
row:

    lay    [n, 24]      the row's own surroundings, E074's numbers (fcgs_geo.geometry): the logarithms of the distances to its 1st, 4th and
                        16th neighbour and of the mean squared one to the 3 nearest (3DGS's initial scale), of the three eigenvalues of
                        the 16 nearest's covariance, the squares and products of its normal's (the smallest's) and of its main direction's
                        (the largest's) components, the logarithms of the Gaussians in its cell of five grids; standardised over the part.
    apart  [n, 64, 10]  the row against each candidate: the differences of six log lengths (the distance to the 4th and to the 16th neighbour,
                        the initial scale, the square roots of the three eigenvalues; cut at 4), (n n_k)^2 of the normals, (t t_k)^2 of the
                        main directions, and how far off the row's plane the candidate lies, (d n)^2 / d^2, and off its own, (d n_k)^2 / d^2.

A candidate that lies like the row is the likelier source of a copy (`apart`), and a larger spacing means larger Gaussians (both). Both sides
compute them from the same decoded positions with the same code, in fp64 on the CPU. Kept in fp16.
"""
from __future__ import annotations

import numpy as np
import torch

LENGTHS, PAIRS, NUMBERS = 6, 10, 24
NEIGHBOURS = 16
GRID = 2 ** 16 - 1                                                      # FCGS's grid of a part's box for G-PCC
CELL_SHIFTS = (10, 8, 6, 4, 2)                                          # 64 ... 16,384 cells per axis
LONGEST = 4.0
CHUNK = 2048


def sites(world: np.ndarray, workers: int = 4) -> dict:
    """The surroundings of every row of a part, from its decoded positions [n, 3] (in prepare's order): "own" [n, 24], and what `apart` is made
    of: "size" [n, 6], "normal" and "main" [n, 3], "world" [n, 3]; on the CPU."""
    from scipy.spatial import cKDTree

    world = np.asarray(world, dtype=np.float64)
    n, lo, hi = len(world), world.min(0), world.max(0)
    floor = max(float(((hi - lo) / GRID).min()) / 2, 1e-12)
    k = min(NEIGHBOURS + 1, n)
    dist, idx = cKDTree(world).query(world, k=k, workers=workers)
    dist, idx = dist.reshape(n, k)[:, 1:], idx.reshape(n, k)[:, 1:]
    if k < NEIGHBOURS + 1:                                              # a part smaller than 17 Gaussians: the farthest again
        assert k > 1, n
        dist, idx = (np.concatenate([t, np.repeat(t[:, -1:], NEIGHBOURS + 1 - k, 1)], 1) for t in (dist, idx))
    near = np.log(np.maximum(dist[:, [0, 3, 15]], floor))
    start = np.log(np.maximum((dist[:, :3] ** 2).mean(1, keepdims=True), floor ** 2))
    ev, vec = np.empty((n, 3)), np.empty((n, 3, 3))
    for a in range(0, n, 100_000):                                      # (2.4 GB for a whole part's neighbours and their products at once)
        nb = world[idx[a: a + 100_000]]
        nb = nb - nb.mean(1, keepdims=True)
        ev[a: a + 100_000], vec[a: a + 100_000] = np.linalg.eigh(np.einsum("nki,nkj->nij", nb, nb) / NEIGHBOURS)      # ascending
    ev = np.log(np.maximum(ev, floor ** 2))
    up = np.triu_indices(3)
    normal, main = vec[:, :, 0], vec[:, :, 2]
    own = [near, start, ev, *((v[:, :, None] * v[:, None, :])[:, up[0], up[1]] for v in (normal, main))]
    grid = np.round((world - lo) / np.maximum(hi - lo, 1e-30) * GRID).astype(np.int64)
    for shift in CELL_SHIFTS:
        cell, side = grid >> shift, (GRID + 1) >> shift
        _, inverse, counts = np.unique((cell[:, 0] * side + cell[:, 1]) * side + cell[:, 2], return_inverse=True, return_counts=True)
        own.append(np.log(counts[inverse.reshape(-1)].astype(np.float64))[:, None])
    own = np.concatenate(own, 1)
    own = (own - own.mean(0)) / (own.std(0) + 1e-6)
    size = np.concatenate([near[:, 1:], 0.5 * start, 0.5 * ev], 1)
    return {"own": torch.from_numpy(own).half(), **{key: torch.from_numpy(np.ascontiguousarray(v)).float() for key, v in (("size", size), ("normal", normal), ("main", main))},
            "world": torch.from_numpy(world.copy())}


class Around:
    """What the rows of one stream can read of them. `parts`: `sites` of the scene's parts up to this one; `rows`: per part the stream's rows (a
    mask; None: all of them)."""

    def __init__(self, parts: list[dict], rows: list, device):
        assert len(parts) == len(rows), (len(parts), len(rows))
        self.device = device

        def of(key: str, which) -> list:
            return [p[key] if r is None else p[key][r] for p, r in list(zip(parts, rows))[which]]

        keys = ("size", "normal", "main", "world")
        self.lay, self.own = of("own", slice(-1, None))[0], {k: of(k, slice(-1, None))[0] for k in keys}
        self.earlier = {k: torch.cat(of(k, slice(0, -1))) for k in keys} if len(parts) > 1 else None

    def _at(self, key: str, i: np.ndarray, bank) -> torch.Tensor:
        """The candidates' [n, 64, .] (`bank`: which of them are rows of the earlier parts)."""
        if bank is None or not bank.any():
            return self.own[key][torch.from_numpy(i)]
        out = self.own[key][torch.from_numpy(np.where(bank, 0, i))]
        out[torch.from_numpy(bank)] = self.earlier[key][torch.from_numpy(i[bank])]
        return out

    def cues(self, rows: torch.Tensor, found: dict | None) -> dict:
        """{"lay", "apart"} of the rows [n] and their candidates (fcgs_memory.Positions.near; None: rows without any)."""
        rows, out = rows.cpu(), []
        for a in range(0, len(rows), CHUNK) if found is not None else ():
            here, i = rows[a: a + CHUNK], np.asarray(found["i"][a: a + CHUNK], dtype=np.int64)
            bank = None if found.get("bank") is None else found["bank"][a: a + CHUNK]
            mine, other = {k: v[here].to(self.device) for k, v in self.own.items()}, {k: self._at(k, i, bank).to(self.device) for k in self.own}
            away = (other["world"] - mine["world"][:, None]).float()
            far = (away ** 2).sum(-1).clamp_min(1e-30)

            def along(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
                return (u * v).sum(-1) ** 2

            out.append(torch.cat([(mine["size"][:, None] - other["size"]).clamp(-LONGEST, LONGEST),
                                  torch.stack([along(mine["normal"][:, None], other["normal"]), along(mine["main"][:, None], other["main"]),
                                               along(away, mine["normal"][:, None]) / far, along(away, other["normal"]) / far], -1).clamp(0, 1)], -1).half())
        return {"lay": self.lay[rows].to(self.device),
                "apart": torch.cat(out) if out else torch.zeros(len(rows), 64, PAIRS, dtype=torch.float16, device=self.device)}


def told(makers: list, rows: torch.Tensor, found: dict | None) -> dict:
    """The cues of all `makers` (fcgs_colours.Tints, Around) for the rows."""
    return {k: v for m in makers for k, v in m.cues(rows, found).items()}
