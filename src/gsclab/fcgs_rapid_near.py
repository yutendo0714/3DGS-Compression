"""The candidates of the rows and the lie of the positions, by the kernels of fcgs_rapid_near.cu: what gsclab.fcgs_near finds with some twenty kernels of PyTorch a group of questions, in one.

    Tree        points under a tree of boxes;
    Finder      a stream of a part: per sub-stage (gsclab.fcgs_scene_errors.Reach.starts) the 64 nearest of the rows decoded before it, in the part and in the scene's earlier parts;
    around      gsclab.fcgs_sites.sites of a part.

Distances are those of the world: the frame that the memory measures in is the world moved and scaled alike on its three axes, so the nearest are the same but where two distances differ by
less than the frame's rounding. Of equal ones the part's row comes first, then the lower one."""
from __future__ import annotations

from bisect import bisect_right
from pathlib import Path

import torch

from .fcgs_near import curve
from .fcgs_rapid_reader import Program
from .fcgs_sites import CELL_SHIFTS, GRID, NEIGHBOURS

SOURCE = Path(__file__).with_name("fcgs_rapid_near.cu")
LEAF, NEAR = 32, 64
AT_ONCE = 1 << 17                                    # questions a kernel answers (a kernel must not hold the card for long)
THREADS = 64


def program(device) -> Program:
    return Program({"LEAF": LEAF}, device, SOURCE)


def along_curve(xyz: torch.Tensor) -> torch.Tensor:
    """The points' numbers in the order of the curve through their box."""
    p = xyz.double()
    return torch.argsort(curve(p, p.amin(0), p.amax(0)), stable=True) if len(p) else torch.zeros(0, dtype=torch.int64, device=xyz.device)


class Tree:
    def __init__(self, points: torch.Tensor, names: torch.Tensor):
        """`points` [n, 3] (fp32) in the order of a curve, `names` [n]."""
        n, device = len(points), points.device
        self.leaves = L = 1 << max(0, (n + LEAF - 1) // LEAF - 1).bit_length()
        inf = float("inf")
        self.points, self.name = torch.full((L * LEAF, 3), inf, device=device), torch.zeros(L * LEAF, dtype=torch.int32, device=device)
        self.points[:n], self.name[:n] = points, names.int()
        self.box = torch.zeros(2 * L, 6, device=device)
        p = self.points.view(L, LEAF, 3)
        self.box[L:, :3], self.box[L:, 3:] = p.amin(1), torch.where(torch.isinf(p), -inf, p).amax(1)
        while L > 1:
            two, L = self.box[L: 2 * L].view(L // 2, 2, 6), L // 2
            self.box[L: 2 * L, :3], self.box[L: 2 * L, 3:] = two[..., :3].amin(1), two[..., 3:].amax(1)

    def args(self) -> tuple:
        return self.box, self.points, self.name, self.leaves


def _pieces(asked: torch.Tensor):
    for i in range(0, len(asked), AT_ONCE):
        yield asked[i: i + AT_ONCE].contiguous()


class Finder:
    """`xyz` [n, 3]: the part's rows of a stream, `starts`: the first rows of its sub-stages, `earlier` [m, 3]: the stream's rows of the scene's earlier parts, which stand before the part's in the
    table."""

    def __init__(self, run: Program, xyz: torch.Tensor, starts, earlier: torch.Tensor | None):
        self.run, self.xyz, self.starts, self.first = run, xyz.contiguous(), [int(s) for s in starts], 0 if earlier is None else len(earlier)
        self.order = along_curve(xyz)
        self.none = Tree(xyz[:1], torch.zeros(1, device=xyz.device))
        self.bank = None
        if self.first >= NEAR:
            by = along_curve(earlier)
            self.bank = Tree(earlier[by], by)

    def sub_stage(self, row: int) -> int:
        return bisect_right(self.starts, row) - 1

    def some(self, row: int) -> bool:
        """Whether the row has candidates."""
        return self.bank is not None or self.starts[self.sub_stage(row)] >= NEAR

    def ids(self, u: int) -> torch.Tensor | None:
        """[rows of the sub-stage, 64] the candidates as rows of the table, the nearest first; None: fewer than 64 rows decoded before."""
        a, b = self.starts[u], self.starts[u + 1] if u + 1 < len(self.starts) else len(self.xyz)
        own = a >= NEAR
        if not own and self.bank is None:
            return None
        before = self.order[self.order < a] if own else None
        tree, none = Tree(self.xyz[before], before) if own else self.none, (*self.none.args()[:3], 0)
        out = torch.zeros(b - a, NEAR, dtype=torch.int32, device=self.xyz.device)
        for asked in _pieces(self.order[(self.order >= a) & (self.order < b)].int()):
            self.run("nearest", -(-len(asked) // THREADS), *(tree.args() if own else none), *(self.bank.args() if self.bank else none), self.xyz, asked, out, a, self.first, NEAR, len(asked))
        return out


def around(run: Program, xyz: torch.Tensor) -> dict:
    """gsclab.fcgs_sites.sites of a part's positions [n, 3] (fp32): "own" [n, 24] (fp16), "size" [n, 6], "normal" and "main" [n, 3]; the same numbers but for rounding and the signs of the two
    directions (which are read squared or as their products)."""
    n, device = len(xyz), xyz.device
    assert n > 1, n
    y = xyz.double()
    lo, hi = y.amin(0), y.amax(0)
    floor = ((hi - lo) / GRID).min().div(2).clamp_min(1e-12).view(1)
    order = along_curve(xyz)
    tree = Tree(xyz[order], order)
    raw, normal, main = torch.zeros(n, 7, dtype=torch.float64, device=device), torch.zeros(n, 3, device=device), torch.zeros(n, 3, device=device)
    for asked in _pieces(order.int()):
        run("lies", -(-len(asked) // THREADS), *tree.args(), xyz.contiguous(), asked, floor, raw, normal, main, min(NEIGHBOURS + 1, n), len(asked))
    up = torch.triu_indices(3, 3, device=device)
    own = [raw, *((v[:, up[0]] * v[:, up[1]]) for v in (normal.double(), main.double()))]
    grid = torch.round((y - lo) / (hi - lo).clamp_min(1e-30) * GRID).long()
    for shift in CELL_SHIFTS:
        cell, side = grid >> shift, (GRID + 1) >> shift
        _, inverse, counts = torch.unique((cell[:, 0] * side + cell[:, 1]) * side + cell[:, 2], return_inverse=True, return_counts=True)
        own.append(counts[inverse].double().log()[:, None])
    own = torch.cat(own, 1)
    own = (own - own.mean(0)) / (own.std(0, unbiased=False) + 1e-6)
    return {"own": own.half(), "size": torch.cat([raw[:, 1:3], 0.5 * raw[:, 3:]], 1).float(), "normal": normal, "main": main}
