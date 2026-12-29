"""The restorer's last layer solved anew by the encoder for each scene, and sent (docs/experiments/E103_restored_values.md).

What a network that all scenes share (gsclab.fcgs_restorer) cannot know is how this scene's decoded numbers err, and the decoder cannot learn it: the true numbers never arrive there. The encoder has them. It
takes what the network's last layer reads of every row (its features h, and a 1) as given and looks for the one matrix a path that makes the pictures of the decoded scene most like those of the uncompressed one,
seen by the training views' cameras (renderings, no photographs):

    a row's correction = the shared network's + h D,     D = turn (Z unit)

for the 48 colours and the 8 numbers of the geometry (opacity, log scales, rotation; the rounding of a row's geometry cannot be told from the row, but what all of them do to the pictures can be made good).
`turn`: axes in which the features are of one size and do not go together. The network brings them with it (`axes`, measured once on training scenes): axes from the scene's own rows could come out turned
or mirrored on another machine. `unit`: the size of what the coding took, column by column. The feq path's colours stay inside half of their step, all other corrections within MOST units (`bounded`):
without that, rows at which the training views hardly look are thrown far off. Z is rounded and written (gsclab.table_coder): some thousand bytes a scene, a thousandth of its file.

    Layer(s, net)                   the features of a decoded scene's rows, path by path, and their axes
    layer.solve(views, steps)       Z by Adam, one training view a step; `ridge` holds back what the pictures do not ask for, `moved` cameras look beside the training views' (the uncompressed scene can be
                                    drawn from anywhere)
    layer.matrices(Z)               D as the network's forward takes it (`change`)
    written(Z, step), read(codes)   the bytes that are sent, and Z as they give it back
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch

AT_ONCE = 1 << 17                                    # rows a product takes
LEAST = 1e-4                                         # an axis along which the features spread less than this share of the most (their squares) is not stretched to the size of the others: what it shows is rounding
MOST = 1.5                                           # units of the coding's error within which the corrections stay
KEPT = 96                                            # pictures of the uncompressed scene that are kept on the card (8 bits a number)
STEPS = 0.005, 0.01, 0.02, 0.03, 0.05, 0.1           # of Z's integers: the first byte says which
GROUP, KIND = np.r_[np.arange(48) // 3, 16: 24], np.r_[np.repeat([0, 1, 2, 3], [3, 9, 15, 21]), np.full(8, 4)]              # columns that the coder takes for neighbours of each other, and for alike


def written(z: torch.Tensor, step: float) -> bytes:
    from . import table_coder

    return bytes([STEPS.index(step)]) + table_coder.write((z / step).round().int().cpu().numpy(), GROUP, KIND)


def read(codes: bytes, F: int, device="cuda") -> torch.Tensor:
    from . import table_coder

    return torch.from_numpy(table_coder.read(codes[1:], (2, F, 56), GROUP, KIND)).to(device) * STEPS[codes[0]]


def moved(views: list, far: float, turned: float, seed: int = 0) -> list:
    """Cameras beside the given ones: each goes some way in a drawn direction (normally distributed, `far` of the median distance between a camera and its nearest neighbour) and is turned about a drawn axis
    (`turned` degrees)."""
    rng = np.random.default_rng([103, 7, seed])
    eyes = np.stack([-v.R @ v.T for v in views])                        # (3DGS's R is camera to world: x_camera = R' x + T)
    apart = np.linalg.norm(eyes[:, None] - eyes[None], axis=-1) + np.diag(np.full(len(eyes), np.inf))
    unit, out = float(np.median(apart.min(1))) if len(eyes) > 1 else 0.0, []
    for v, eye in zip(views, eyes):
        w = rng.normal(size=3)
        w *= math.radians(turned) * abs(rng.normal()) / np.linalg.norm(w)
        a, K = np.linalg.norm(w) + 1e-12, np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
        R = v.R @ (np.eye(3) + math.sin(a) / a * K + (1 - math.cos(a)) / a ** 2 * K @ K)
        out.append(dataclasses.replace(v, R=R.astype(v.R.dtype), T=(-R.T @ (eye + far * unit * rng.normal(size=3))).astype(v.T.dtype)))
    return out


def bounded(by: torch.Tensor, fea, unit: torch.Tensor, step) -> torch.Tensor:
    """The corrections [n, 56] kept where they may be: the feq path's colours end at half of the step, everything else bends at MOST units [.., 56] of its error."""
    most = MOST * unit
    bent = most * torch.tanh(by / most)
    colours = torch.where(fea, bent[:, :48], torch.minimum(torch.maximum(by[:, :48], -0.5 * step), 0.5 * step))
    return torch.cat([colours, bent[:, 48:]], 1)


@torch.no_grad()
def features(s, net, most: int | None = None) -> tuple[list, list, torch.Tensor]:
    """By path (fea, feq): the rows [n] and what the network's last layer reads of them [n, F] (fp16), a 1 behind it; and [N, 56] (fp16) the corrections that the network makes by itself. most: only so many
    rows a path, evenly drawn (the others' corrections are not made)."""
    from .fcgs_restorer import pieces

    device, read = s.pos.device, []
    rows = [r[:: -(-len(r) // most)] if most and len(r) > most else r for r in (s.fea.nonzero()[:, 0], (~s.fea).nonzero()[:, 0])]
    h = [torch.ones(len(r), net.last[-1].in_features + 1, dtype=torch.half, device=device) for r in rows]
    first = torch.zeros(len(s.pos), 56, dtype=torch.half, device=device)
    hook = net.last[-1].register_forward_pre_hook(lambda m, a: read.append(a[0]))
    try:
        for path, x in zip(rows, h):
            for i, y in zip(path.split(pieces(net)), x.split(pieces(net))):
                with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
                    first[i] = net(*s.shown(net, i)).half()
                y[:, :-1] = read.pop().half()
    finally:
        hook.remove()
    return rows, h, first


def moment(x: torch.Tensor) -> torch.Tensor:
    """[F, F]: the mean product of the features [n, F]."""
    return sum(y.double().T @ y.double() for y in x.split(AT_ONCE)) / len(x)


def axes_of(moment: torch.Tensor) -> torch.Tensor:
    """[F, F], column by column: axes along which features with these mean products are of size 1 and do not go together, the widest first."""
    size, axes = torch.linalg.eigh(moment)
    return (axes / size.clamp_min(LEAST * size[-1]).sqrt()).flip(1).float()


class Layer:
    """The change of the last layer for one scene; Z [2, F, 56]."""

    def __init__(self, s, net):
        self.s, (self.rows, self.h, self.first) = s, features(s, net)
        self.unit, self.step, self.turn = net.sizes(s.rate), net.step[s.rate], net.axes[s.rate]
        if not self.turn.any():                                         # (not measured yet: the scene's own)
            self.turn = torch.stack([axes_of(moment(x)) if len(x) else torch.zeros_like(self.turn[0]) for x in self.h])

    def none(self) -> torch.Tensor:
        return torch.zeros(2, self.turn.shape[1], 56, device=self.turn.device)

    def matrices(self, z: torch.Tensor) -> torch.Tensor:
        """D [2, F, 56]."""
        return self.turn @ (z * self.unit[:, None])

    def _pieces(self, seen: list | None):
        """(path, its rows' numbers among `rows[path]`), some thousands at a time: all rows, or the seen ones."""
        for p, rows in enumerate(self.rows):
            for i in (torch.arange(len(rows), device=rows.device) if seen is None else seen[p]).split(AT_ONCE):
                yield p, i

    @torch.no_grad()
    def corrections(self, z: torch.Tensor, seen: list | None = None) -> torch.Tensor:
        """All rows' [N, 56]: the shared network's and the change. seen: only those of the rows rows[p][seen[p]], path after path."""
        d, path, got = self.matrices(z), torch.tensor([True, False], device=z.device), []
        for p, i in self._pieces(seen):
            got.append(bounded(self.first[self.rows[p][i]].float() + self.h[p][i].float() @ d[p], path[p], self.unit[p], self.step))
        if seen is not None:
            return torch.cat(got)
        out = self.first.float()
        for (p, i), by in zip(self._pieces(None), got):
            out[self.rows[p][i]] = by
        return out

    @torch.no_grad()
    def slope(self, by_number: torch.Tensor, corrections: torch.Tensor, seen: list | None = None) -> torch.Tensor:
        """The slope by Z of what has the slope [n, 56] by the corrections (as they stand: `corrections`, of the same rows; the feq path's end is passed over)."""
        g, a = self.none(), 0
        for p, i in self._pieces(seen):
            here, where = slice(48, 56) if p else slice(0, 56), self.rows[p][i] if seen is None else slice(a, a + len(i))
            by, a = by_number[where].clone(), a + len(i)
            by[:, here] *= 1 - (corrections[where][:, here] / (MOST * self.unit[p, here])).pow(2)
            g[p] += self.h[p][i].float().T @ by
        return self.turn.transpose(1, 2) @ g * self.unit[:, None]

    @torch.no_grad()
    def _shown(self, view) -> tuple:
        """What the uncompressed scene shows from there [3, H, W], and the rows that it or the decoded one shows there, path by path (as `seen`)."""
        from .fcgs_restorer import draw

        s = self.s
        want, a = draw(s.pos, s.own_geo, view, s.own.float(), radii=True)
        a = (a > 0) | (draw(s.pos, s.geo, view, s.dec.float(), radii=True)[1] > 0)
        return want.clamp(0, 1), [a[rows].nonzero()[:, 0].int() for rows in self.rows]

    def solve(self, views: list, steps: int, lr: float, base: float, z: torch.Tensor | None = None, rise: float = 0.1, ridge: float = 0.0) -> torch.Tensor:
        """Z moved by Adam, a view a step, along the slope of the picture's squared error against the uncompressed scene's, in units of `base` (gsclab.fcgs_restorer.decoder_error), and of ridge x the mean
        squared change of a path's rows, in their units, over the rows and the 56 numbers (in the axes' measure the features are of one size, so this is the sum of Z's squares): it keeps still those rows of
        which the views show little."""
        from .fcgs_restorer import draw

        s, z = self.s, self.none() if z is None else z.clone()
        m, v, kept = torch.zeros_like(z), torch.zeros_like(z), {}
        order = torch.cat([torch.randperm(len(views), generator=torch.Generator().manual_seed(k)) for k in range(-(-steps // len(views)))]).tolist()[: steps]
        for k, j in enumerate(order):
            if j in kept:
                want, seen = kept[j][0].float() / 255, kept[j][1]
            else:
                want, seen = self._shown(views[j])
                if len(kept) < KEPT:
                    kept[j] = (want * 255).round().to(torch.uint8), seen
            rows = torch.cat([rows[i] for rows, i in zip(self.rows, seen)])
            now = self.corrections(z, seen).requires_grad_(True)
            error = (draw(s.pos[rows], s.geo[rows] + now[:, 48:], views[j], s.dec[rows].float() + now[:, :48]).clamp(0, 1) - want).pow(2).mean() / base
            g = self.slope(torch.autograd.grad(error, now)[0], now.detach(), seen) + ridge / 56 * 2 * z
            m.lerp_(g, 0.1)
            v.lerp_(g * g, 0.001)
            along = min(1.0, (k + 1) / max(1.0, rise * steps)) * 0.5 * (1 + math.cos(math.pi * max(0.0, (k + 1 - rise * steps) / ((1 - rise) * steps))))
            z -= along * lr * (m / (1 - 0.9 ** (k + 1))) / ((v / (1 - 0.999 ** (k + 1))).sqrt() + 1e-12)
        return z
