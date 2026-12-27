"""The candidates of the memories' rows, found by the card: what gsclab.fcgs_scene_errors.ScenePositions finds with KD-trees on the CPU (a Reach's: the 64 nearest rows decoded
before the row's sub-stage, in the part and in the scene's earlier parts), for the quick codec. The positions of a part are known before its first symbol, so all rows of a
sub-stage are asked at once.

The search is exact. Points and questions are put in the order of a space-filling curve; the points in blocks of `BLOCK`, the questions in groups, each with its box. A group
measures its distances to the points of the blocks whose boxes are nearest to its own box, and a question is answered if its k-th distance is less than the distance between its
group's box and the nearest box left out; the others are asked again, alone and of more blocks. Nearest first; of equal distances the lower index (of a part's row and an earlier
part's: the part's row). The KD-trees order equal distances their own way: apart from those, the answers are the same."""
from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch

BLOCK = 64                 # points a block
GROUP = 32                 # questions a group at the most
BLOCKS = 48                # blocks a group asks first
ENTRIES = 1 << 23          # distances (fp64) and bounds between boxes held at once
SPARE = 16                 # neighbours taken beyond the k-th, to order equal distances
ROWS = 1 << 15             # rows whose candidates are on the card at once


def curve(p: torch.Tensor, low: torch.Tensor, high: torch.Tensor, bits: int = 20) -> torch.Tensor:
    """The places of the points [n, 3] along a Z-order curve through the box low .. high (points outside: at its faces)."""
    c = ((p - low) / (high - low).clamp(min=1e-300)).clamp(0, 1).mul((1 << bits) - 1).long()
    for shift, mask in ((32, 0x1F00000000FFFF), (16, 0x1F0000FF0000FF), (8, 0x100F00F00F00F00F), (4, 0x10C30C30C30C30C3), (2, 0x1249249249249249)):
        c = (c | (c << shift)) & mask
    return c[:, 0] | (c[:, 1] << 1) | (c[:, 2] << 2)


class Blocks:
    """Points [n, 3] (fp64, on a device) in blocks of neighbours, each with its box."""

    def __init__(self, points: torch.Tensor):
        n = len(points)
        self.n, self.low, self.high = n, points.amin(0), points.amax(0)
        order = torch.argsort(curve(points, self.low, self.high), stable=True)
        m = (n + BLOCK - 1) // BLOCK
        self.index = torch.full((m * BLOCK,), -1, dtype=torch.int64, device=points.device)
        self.index[:n] = order
        p = torch.full((m * BLOCK, 3), float("inf"), dtype=torch.float64, device=points.device)
        p[:n] = points[order]
        self.index, self.points = self.index.view(m, BLOCK), p.view(m, BLOCK, 3)
        self.lows = self.points.amin(1)
        self.highs = torch.where(torch.isinf(self.points), -float("inf"), self.points).amax(1)

    def _bounds(self, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        """Squared distances between boxes [g, 3] and the blocks' [g, m], never more than the true ones (fp32)."""
        out = torch.zeros((len(low), len(self.lows)), dtype=torch.float32, device=low.device)
        for d in range(3):
            gap = self.lows[None, :, d] - high[:, None, d]
            gap = torch.maximum(gap, low[:, None, d] - self.highs[None, :, d], out=gap).clamp_(min=0).float()
            out.addcmul_(gap, gap)
        return out.mul_(1 - 1e-5)

    def _ask(self, y: torch.Tensor, group: int, blocks: int, k: int) -> tuple:
        """(squared distances [n, k], indices [n, k], whether they are surely the nearest [n]) of the questions y (in the curve's order)."""
        n, m = len(y), len(self.lows)
        blocks, some = min(blocks, m), min(k + SPARE, self.n)
        groups = (n + group - 1) // group
        full = torch.cat([y, y[-1:].expand(groups * group - n, 3)]).view(groups, group, 3)
        d_out, i_out, sure = [], [], []
        step = max(1, min(2 * ENTRIES // ((2 * group + 4) * blocks * BLOCK), ENTRIES // m))      # (per group: the blocks' points and indices, then two numbers a question)
        for a in range(0, groups, step):
            q = full[a:a + step]
            bound = self._bounds(q.amin(1), q.amax(1))
            left, near = torch.topk(bound, min(blocks + 1, m), dim=1, largest=False)
            beyond = left[:, blocks].double() if m > blocks else torch.full((len(q),), float("inf"), dtype=torch.float64, device=y.device)
            near = near[:, :blocks]
            p, index = self.points[near].view(len(q), 1, blocks * BLOCK, 3), self.index[near].view(len(q), 1, blocks * BLOCK).expand(-1, group, -1)
            d2 = torch.zeros((len(q), group, blocks * BLOCK), dtype=torch.float64, device=y.device)
            for d in range(3):
                gap = q[:, :, None, d] - p[..., d]
                d2.addcmul_(gap, gap)
            if some > blocks * BLOCK:
                raise ValueError(f"{blocks} blocks hold fewer than {some} points")
            found, at = torch.topk(d2, some, dim=2, largest=False)
            index = index.gather(2, at)
            by = torch.argsort(index, dim=2)                             # equal distances: the lower index first
            found, index = found.gather(2, by), index.gather(2, by)
            by = torch.argsort(found, dim=2, stable=True)
            found, index = found.gather(2, by), index.gather(2, by)
            ok = found[..., k - 1] < beyond[:, None]
            if some > k and some < self.n:                                # (as many equal distances as were taken beyond the k-th: not told apart)
                ok &= found[..., k - 1] < found[..., some - 1]
            d_out.append(found[..., :k].reshape(-1, k)), i_out.append(index[..., :k].reshape(-1, k)), sure.append(ok.reshape(-1))
        return torch.cat(d_out)[:n], torch.cat(i_out)[:n], torch.cat(sure)[:n]

    def group(self, questions: int) -> int:
        """Questions a group: as many as lie among about 256 of the points, if both are spread alike."""
        return max(1, min(GROUP, 256 * questions // self.n))

    def near(self, y: torch.Tensor, k: int, group: int | None = None) -> tuple:
        """The k nearest points of every question y [n, 3]: squared distances [n, k] (fp64) and indices [n, k], nearest first."""
        if self.n < k:
            raise ValueError(f"{self.n} points, {k} asked for")
        order = torch.argsort(curve(y, self.low, self.high), stable=True)
        d_all = torch.empty((len(y), k), dtype=torch.float64, device=y.device)
        i_all = torch.empty((len(y), k), dtype=torch.int64, device=y.device)
        group, blocks = group or self.group(len(y)), max(BLOCKS, (k + SPARE + BLOCK - 1) // BLOCK + 1)
        while len(order):
            d, i, sure = self._ask(y[order], group, blocks, k)
            if blocks >= len(self.lows):
                sure = torch.ones_like(sure)                             # (every point was looked at)
            d_all[order[sure]], i_all[order[sure]] = d[sure], i[sure]
            order, group, blocks = order[~sure], 1, blocks * 4
        return d_all, i_all


class OnCard:
    """Stands for fcgs_quick_codec.Ahead: the candidates of a stream's files (`files`: the first and the last row + 1, in the coder's order), those of a sub-stage found together
    when its first file is asked for. `memory`: makes the context in which the card searches (whose memory it takes; nothing on the card outlives a search)."""

    def __init__(self, pos, files: list, k: int, device, memory=nullcontext):
        self.pos, self.view, self.files, self.k, self.device, self.memory = pos.pos, pos.view, files, k, device, memory
        self.starts = [int(a) for a in getattr(self.pos, "starts", sorted({0, *self.pos.cum[1:4]}))]            # (without sub-stages: the stages)
        self.next, self.have = 0, None
        self.xyz = torch.as_tensor(np.ascontiguousarray(self.pos.xyz), dtype=torch.float64, device=device)
        self.earlier = self.bank = None
        if self.view is not None and len(self.view) >= k:
            self.earlier = torch.as_tensor(np.ascontiguousarray(self.view.xyz), dtype=torch.float64, device=device)
            self.bank = Blocks(self.earlier)

    def _sub_stage(self, a: int, b: int, start: int) -> tuple:
        """fcgs_scene_memory.scene_near and .scene_offsets of the rows a .. b-1, whose candidates of the part are its first `start` rows."""
        from .fcgs_scene_memory import BANK_GAP
        from .fcgs_window_memory import OWN_GAP

        rows, k = np.arange(a, b, dtype=np.int64), self.k
        n, own, bank, y = b - a, start >= k, self.bank is not None, self.xyz[a:b]
        stage = self.pos.stages(rows)
        if not own and not bank:
            return {"i": np.full((n, k), -1, dtype=np.int64), "d2": np.zeros((n, k)), "valid": np.zeros(n, dtype=bool), "stage": stage,
                    "gap": np.ones((n, k), dtype=np.int64), "bank": np.zeros((n, k), dtype=bool)}, np.zeros((n, k, 3))
        sources = ([(Blocks(self.xyz[:start]), False)] if own else []) + ([(self.bank, True)] if bank else [])
        cum = torch.as_tensor(np.asarray(self.pos.cum[1:4], dtype=np.int64), device=self.device)
        row_stage = torch.as_tensor(stage, device=self.device)
        found = {"i": np.empty((n, k), dtype=np.int64), "d2": np.empty((n, k)), "valid": np.ones(n, dtype=bool), "stage": stage, "gap": np.empty((n, k), dtype=np.int64),
                 "bank": np.empty((n, k), dtype=bool)}
        offsets = np.empty((n, k, 3))
        for some in torch.argsort(curve(y, y.amin(0), y.amax(0)), stable=True).split(ROWS):              # (rows near each other: their groups are small in space)
            z, d, i, of = y[some], [], [], []
            for blocks, name in sources:
                dd, ii = blocks.near(z, k, blocks.group(n))
                d.append(dd), i.append(ii), of.append(torch.full_like(ii, name, dtype=torch.bool))
            d, i, of = torch.cat(d, 1), torch.cat(i, 1), torch.cat(of, 1)
            if len(sources) > 1:
                by = torch.argsort(d, dim=1, stable=True)[:, :k]         # (the part's rows are named first)
                d, i, of = d.gather(1, by), i.gather(1, by), of.gather(1, by)
            at = torch.where(of, 0, i)
            cand = self.xyz[at]
            if bank:
                cand = torch.where(of[..., None], self.earlier[torch.where(of, i, 0)], cand)
            gap = row_stage[some][:, None] - torch.searchsorted(cum, at, right=True)
            gap = torch.where(of, BANK_GAP + 1, torch.where(gap == 0, OWN_GAP + 1, gap))
            here = some.cpu().numpy()
            for key, v in (("i", i), ("d2", d), ("gap", gap), ("bank", of)):
                found[key][here] = v.cpu().numpy()
            offsets[here] = (cand - z[:, None]).cpu().numpy()
        return found, offsets

    def get(self) -> tuple:
        a, b = self.files[self.next]
        if self.have is None or a >= self.have[1]:
            u = max(k for k, s in enumerate(self.starts) if s <= a)
            last = self.next
            while last + 1 < len(self.files) and (u + 1 == len(self.starts) or self.files[last + 1][0] < self.starts[u + 1]):
                last += 1
            with self.memory():
                self.have = (a, self.files[last][1], *self._sub_stage(a, self.files[last][1], self.starts[u]))
        assert self.have[0] <= a and b <= self.have[1], (a, b, self.have[:2])
        here = slice(a - self.have[0], b - self.have[0])
        self.next += 1
        return {key: v[here] for key, v in self.have[2].items()}, self.have[3][here]

    def close(self) -> None:
        self.have = None


def surroundings(world: np.ndarray, device) -> dict:
    """gsclab.fcgs_sites.sites on the card: the same numbers but for rounding (and the signs of the two directions, which are read squared or as their products)."""
    from . import fcgs_sites as FS

    y = torch.as_tensor(np.ascontiguousarray(world), dtype=torch.float64, device=device)
    n, lo, hi = len(y), y.amin(0), y.amax(0)
    k, most = min(FS.NEIGHBOURS + 1, n), FS.NEIGHBOURS + 1
    assert k > 1, n
    floor = max(float(((hi - lo) / FS.GRID).min()) / 2, 1e-12)
    blocks = Blocks(y)
    near, start, ev, dirs = (torch.empty((n, *shape), dtype=torch.float64, device=y.device) for shape in ((3,), (1,), (3,), (2, 3)))
    for some in torch.argsort(curve(y, lo, hi), stable=True).split(4 * ROWS):
        d2, i = blocks.near(y[some], k, blocks.group(n))
        d2, i = d2[:, 1:], i[:, 1:]                                      # (the first is the row itself, or one in the same place)
        if k < most:                                                     # a part smaller than 17 Gaussians: the farthest again
            d2, i = (torch.cat([v, v[:, -1:].expand(-1, most - k)], 1) for v in (d2, i))
        dist = d2.sqrt()
        near[some] = dist[:, [0, 3, 15]].clamp_min(floor).log()
        start[some] = d2[:, :3].mean(1, keepdim=True).clamp_min(floor ** 2).log()
        nb = y[i]
        nb = nb - nb.mean(1, keepdim=True)
        values, vectors = (t.to(y.device) for t in torch.linalg.eigh((nb.transpose(1, 2) @ nb / FS.NEIGHBOURS).cpu()))         # ascending (CUDA's solver takes half a megabyte a matrix)
        ev[some] = values.clamp_min(floor ** 2).log()
        dirs[some] = vectors[:, :, [0, 2]].transpose(1, 2)
    up = torch.triu_indices(3, 3, device=y.device)
    normal, main = dirs[:, 0], dirs[:, 1]
    own = [near, start, ev, *((v[:, :, None] * v[:, None, :])[:, up[0], up[1]] for v in (normal, main))]
    grid = torch.round((y - lo) / (hi - lo).clamp_min(1e-30) * FS.GRID).long()
    for shift in FS.CELL_SHIFTS:
        cell, side = grid >> shift, (FS.GRID + 1) >> shift
        _, inverse, counts = torch.unique((cell[:, 0] * side + cell[:, 1]) * side + cell[:, 2], return_inverse=True, return_counts=True)
        own.append(counts[inverse].double().log()[:, None])
    own = torch.cat(own, 1)
    middle, spread = own.mean(0), own.std(0, unbiased=False) + 1e-6
    own.sub_(middle).div_(spread)
    size = torch.cat([near[:, 1:], 0.5 * start, 0.5 * ev], 1)
    return {"own": own.half().cpu(), "size": size.float().cpu(), "normal": normal.float().cpu(), "main": main.float().cpu(), "world": torch.from_numpy(np.array(world, dtype=np.float64))}
