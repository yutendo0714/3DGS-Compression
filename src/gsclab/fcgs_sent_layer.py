"""The restorer's last layer solved anew by the encoder for each scene, and sent (docs/experiments/E103_restored_values.md).

What a network that all scenes share (gsclab.fcgs_restorer) cannot know is how this scene's decoded numbers err, and the decoder cannot learn it: the true numbers never arrive there. The encoder has them. It
takes what the network's last layer reads of every row (its features h, and a 1) as given and looks for the matrices that make the pictures of the decoded scene most like those of the uncompressed one,
seen by the training views' cameras (renderings, no photographs):

    a row's correction = the shared network's + h D,     D = turn ((Z + Z_box) size)

for the 48 colours and the 8 numbers of the geometry (opacity, log scales, rotation; the rounding of a row's geometry cannot be told from the row, but what all of them do to the pictures can be made good).
One matrix a path for the whole scene, Z, and what every one of `many` boxes of the space adds to it, Z_box: what is sent can grow with the scene, as what a point of the pictures' error is worth does.
`turn`: axes in which the features are of one size and do not go together. The network brings them with it (`axes`, measured once on training scenes): axes from the scene's own rows could come out turned
or mirrored on another machine. `size`: the size of what the coding took, column by column. The feq path's colours stay inside half of their step, all other corrections within MOST units (`bounded`):
without that, rows at which the training views hardly look are thrown far off. Z is rounded and written (gsclab.table_coder): some thousand bytes a matrix.

The training views leave something open: a row that is small in all of them can be large in another, and there a matrix that nobody has asked about it does harm (with more matrices the training views' error
falls and single test views get worse than they were). So the solution has a second voice (`own`): the distance of the rows' corrections from their true ones, every row counted alike. (Rows drawn by their
size help less.)

    Layer(s, net, many)             the features of a decoded scene's rows along the axes, path by path and box by box, in 8 bits each (a scene of five million Gaussians has them five hundred times over)
    layer.solve(views, steps, ...)  Z by Adam, one training view a step
    layer.matrices(Z)               D as the network's forward takes it (`change`; for a scene without boxes)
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
KEPT = 1 << 30                                       # bytes for the uncompressed scene's pictures (8 bits a number) and the rows that they show, so that they need not be drawn again
FINE = 16                                            # the features along the axes, which are of size 1, are kept in so many parts of 1 and end at 127 of them: what is lost is a thousandth of the corrections
DRAWS, DRAWN = 32, 1 << 16                           # sets of rows for the second voice, and rows a set
STEPS = 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1         # of Z's integers: the first byte says which
GROUP, KIND = np.r_[np.arange(48) // 3, 16: 24], np.r_[np.repeat([0, 1, 2, 3], [3, 9, 15, 21]), np.full(8, 4)]              # columns that the coder takes for neighbours of each other, and for alike


def written(z: torch.Tensor, step: float) -> bytes:
    """Z [1 (+ many), 2, F, 56]: the step, how many boxes, and the integers."""
    from . import table_coder

    return bytes([STEPS.index(step), max(1, len(z) - 1)]) + table_coder.write((z / step).round().int().cpu().numpy(), GROUP, KIND)


def read(codes: bytes, F: int, device="cuda") -> torch.Tensor:
    from . import table_coder

    many = codes[1]
    return torch.from_numpy(table_coder.read(codes[2:], (1 + many * (many > 1), 2, F, 56), GROUP, KIND)).to(device) * STEPS[codes[0]]


def boxes(pos: torch.Tensor, many: int) -> torch.Tensor:
    """[N]: in which of so many boxes of the space (a power of two) each row lies: halved again and again at the median along the side on which most of the rows are spread the widest. The decoder makes the same
    boxes from the same positions, by comparisons alone."""
    assert 1 <= many <= 128 and many & (many - 1) == 0, many
    label, now = torch.zeros(len(pos), dtype=torch.long, device=pos.device), 1
    while now < many:
        new = 2 * label
        for g in range(now):
            i = (label == g).nonzero()[:, 0]
            if len(i) > 1:
                low, high = (pos[i].kthvalue(max(1, int(q * len(i))), dim=0).values for q in (0.05, 0.95))
                x = pos[i, int((high - low).argmax())]
                new[i] += x > x.median()
        label, now = new, 2 * now
    return label


def along_the_way(views: list, many: int, seed: int = 0) -> list:
    """So many cameras on the way from each of the views to the next in the list, every stretch as often as the others, each camera at a drawn place of its stretch (the centre so far along the line, turned so
    far). Where the next one stands far off (more than four times the usual distance) or looks elsewhere (more than 45 degrees off), the view itself. Rows close to the cameras' way can be large in a picture
    between two views and small in both."""
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng([103, 8, seed])
    eyes, turns = np.stack([-v.R @ v.T for v in views]), Rotation.from_matrix(np.stack([v.R for v in views]))                        # (3DGS's R is camera to world: x_camera = R' x + T)
    apart, by = np.linalg.norm(eyes[1:] - eyes[:-1], axis=1), (turns[:-1].inv() * turns[1:]).as_rotvec() if len(views) > 1 else np.zeros((0, 3))
    near = (apart <= 4 * np.median(apart)) & (np.linalg.norm(by, axis=1) <= math.pi / 4) if len(views) > 1 else np.zeros(0, bool)
    out = []
    for j in np.concatenate([rng.permutation(len(views)) for _ in range(-(-many // len(views)))])[: many]:
        v, share = views[j], rng.random()
        if j < len(near) and near[j]:
            R = (turns[j] * Rotation.from_rotvec(share * by[j])).as_matrix()
            v = dataclasses.replace(v, R=R.astype(v.R.dtype), T=(-R.T @ (eyes[j] + share * (eyes[j + 1] - eyes[j]))).astype(np.asarray(v.T).dtype))
        out.append(v)
    return out


def bounded(by: torch.Tensor, fea, unit: torch.Tensor, step) -> torch.Tensor:
    """The corrections [n, 56] kept where they may be: the feq path's colours end at half of the step, everything else bends at MOST units [.., 56] of its error."""
    most = MOST * unit
    bent = most * torch.tanh(by / most)
    colours = torch.where(fea, bent[:, :48], torch.minimum(torch.maximum(by[:, :48], -0.5 * step), 0.5 * step))
    return torch.cat([colours, bent[:, 48:]], 1)


@torch.no_grad()
def features(s, net, most: int | None = None, turn: torch.Tensor | None = None, box: torch.Tensor | None = None) -> tuple[list, list, torch.Tensor]:
    """By path (fea, feq): the rows [n] and what the network's last layer reads of them [n, F] (fp16), a 1 behind it; and [N, 56] (fp16) the corrections that the network makes by itself. most: only so many
    rows a path, evenly drawn (the others' corrections are not made). turn: the features along these axes instead (`along`). box [N]: a path's rows box by box."""
    from .fcgs_restorer import pieces

    device, read_ = s.pos.device, []
    rows = [r[:: -(-len(r) // most)] if most and len(r) > most else r for r in (s.fea.nonzero()[:, 0], (~s.fea).nonzero()[:, 0])]
    rows = rows if box is None else [r[box[r].argsort(stable=True)] for r in rows]
    h = [torch.ones(len(r), net.last[-1].in_features + 1, dtype=torch.half if turn is None else torch.int8, device=device) for r in rows]
    first = torch.zeros(len(s.pos), 56, dtype=torch.half, device=device)
    hook = net.last[-1].register_forward_pre_hook(lambda m, a: read_.append(a[0]))
    try:
        for p, (path, x) in enumerate(zip(rows, h)):
            for i, y in zip(path.split(pieces(net)), x.split(pieces(net))):
                with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
                    first[i] = net(*s.shown(net, i)).half()
                got = read_.pop()
                if turn is None:
                    y[:, :-1] = got.half()
                else:
                    y.copy_(along(torch.nn.functional.pad(got.float(), (0, 1), value=1.0), turn[p]))
    finally:
        hook.remove()
    return rows, h, first


def along(h: torch.Tensor, turn: torch.Tensor) -> torch.Tensor:
    """The features [n, F] (their 1 with them) along the axes, as they are kept."""
    return (h @ turn * FINE).round().clamp(-127, 127).to(torch.int8)


def moment(x: torch.Tensor) -> torch.Tensor:
    """[F, F]: the mean product of the features [n, F]."""
    return sum(y.double().T @ y.double() for y in x.split(AT_ONCE)) / len(x)


def axes_of(moment: torch.Tensor) -> torch.Tensor:
    """[F, F], column by column: axes along which features with these mean products are of size 1 and do not go together, the widest first."""
    size, axes = torch.linalg.eigh(moment)
    return (axes / size.clamp_min(LEAST * size[-1]).sqrt()).flip(1).float()


class Layer:
    """What is sent for one scene: Z [1, 2, F, 56], with boxes [1 + many, 2, F, 56]. Some of the rows are named path by path as (their numbers among `rows[path]`, ascending; where each box's end)."""

    def __init__(self, s, net, many: int = 1):
        self.s, self.many, self.unit, self.step, self.turn = s, many, net.sizes(s.rate), net.step[s.rate], net.axes[s.rate]
        box, measured = boxes(s.pos, many) if many > 1 else None, bool(self.turn.any())
        self.rows, self.x, self.first = features(s, net, turn=self.turn if measured else None, box=box)
        self.ends = [torch.bincount(box[r], minlength=many).cumsum(0) if many > 1 else torch.tensor([len(r)], device=r.device) for r in self.rows]
        self.last = [e.tolist() for e in self.ends]
        if not measured:                                                # (no axes from training scenes yet: the scene's own)
            self.turn = torch.stack([axes_of(moment(h)) if len(h) else torch.zeros_like(self.turn[0]) for h in self.x])
            self.x = [torch.cat([along(y.float(), turn) for y in h.split(AT_ONCE)]) for h, turn in zip(self.x, self.turn)]

    def none(self) -> torch.Tensor:
        return torch.zeros(1 + self.many * (self.many > 1), 2, self.turn.shape[1], 56, device=self.turn.device)

    def matrices(self, z: torch.Tensor) -> torch.Tensor:
        """D [2, F, 56], for the features as the network makes them."""
        assert self.many == 1
        return self.turn @ (z[0] * self.unit[:, None])

    def _pieces(self, seen: list | None):
        """(path, box, its rows' numbers among `rows[path]`), some thousands at a time: all rows, or the seen ones."""
        for p in range(2):
            i, a = None if seen is None else seen[p][0], 0
            for g, b in enumerate(self.last[p] if seen is None else seen[p][1]):
                for c in range(a, b, AT_ONCE):
                    here = slice(c, min(b, c + AT_ONCE))
                    yield p, g, here if i is None else i[here]
                a = b

    def numbers(self, seen: list | None = None) -> torch.Tensor:
        """The rows [n] as `corrections` gives them for `seen`."""
        return torch.cat([rows if seen is None else rows[seen[p][0]] for p, rows in enumerate(self.rows)])

    @torch.no_grad()
    def corrections(self, z: torch.Tensor, seen: list | None = None) -> torch.Tensor:
        """All rows' [N, 56]: the shared network's and the change. seen: only those of the seen rows, path after path."""
        d, path, got = (z[:1] + z[1:] if self.many > 1 else z) * self.unit[:, None] / FINE, torch.tensor([True, False], device=z.device), []
        for p, g, i in self._pieces(seen):
            got.append(bounded(self.first[self.rows[p][i]].float() + self.x[p][i].float() @ d[g, p], path[p], self.unit[p], self.step))
        got = torch.cat(got) if got else self.first[:0].float()
        if seen is not None:
            return got
        out = torch.empty_like(self.first, dtype=torch.float)
        out[self.numbers()] = got
        return out

    @torch.no_grad()
    def slope(self, by_number: torch.Tensor, corrections: torch.Tensor, seen: list | None = None) -> torch.Tensor:
        """The slope by Z of what has the slope [n, 56] by the corrections (as they stand: `corrections`, of the same rows; the feq path's end is passed over)."""
        g, a = torch.zeros(self.many, 2, self.turn.shape[1], 56, device=self.turn.device), 0
        for p, box, i in self._pieces(seen):
            n = i.stop - i.start if isinstance(i, slice) else len(i)
            here, where = slice(48, 56) if p else slice(0, 56), self.rows[p][i] if seen is None else slice(a, a + n)
            by, a = by_number[where].clone(), a + n
            by[:, here] *= 1 - (corrections[where][:, here] / (MOST * self.unit[p, here])).pow(2)
            g[box, p] += self.x[p][i].float().T @ by
        return (torch.cat([g.sum(0, keepdim=True), g]) if self.many > 1 else g) * self.unit[:, None] / FINE

    def _named(self, some: list) -> list:
        """Rows by their numbers among `rows[path]` (ascending), with the boxes' ends."""
        return [(i, torch.searchsorted(i, ends.to(i.dtype)).tolist()) for i, ends in zip(some, self.ends)]

    @torch.no_grad()
    def _shown(self, view) -> tuple:
        """What the uncompressed scene shows from there [3, H, W], and the rows that it or the decoded one shows there (as `seen`)."""
        from .fcgs_restorer import draw

        s = self.s
        want, a = draw(s.pos, s.own_geo, view, s.own.float(), radii=True)
        a = (a > 0) | (draw(s.pos, s.geo, view, s.dec.float(), radii=True)[1] > 0)
        return want.clamp(0, 1), self._named([a[rows].nonzero()[:, 0].int() for rows in self.rows])

    def _drawn(self) -> list:
        """DRAWS sets of DRAWN rows for the second voice, every row as likely as any other."""
        n, m = (len(r) for r in self.rows)
        gen = torch.Generator(self.turn.device).manual_seed(0)
        i = torch.randint(n + m, (DRAWS, min(DRAWN, 4 * (n + m))), generator=gen, device=self.turn.device).sort(1).values
        return [self._named([v[: c].int(), (v[c:] - n).int()]) for v, c in zip(i, (i < n).sum(1).tolist())]

    def solve(self, views: list, steps: int, lr: float, base: float, z: torch.Tensor | None = None, rise: float = 0.1, own: float = 0.0, price: float = 0.0, step: float = 0.01) -> torch.Tensor:
        """Z moved by Adam, a view a step, along the slope of the picture's squared error against the uncompressed scene's, in units of `base` (gsclab.fcgs_restorer.decoder_error), and of own x the mean squared
        distance of drawn rows' corrections (`_drawn`) from their true ones, in units of the coding's error (where one is more than 3 off it pulls as at 3). price: what a byte costs, in the same units: a
        number's bits are taken as log2(1 + (z / step)^2)."""
        from .fcgs_restorer import draw

        s, z = self.s, self.none() if z is None else z.clone()
        m, v, kept, room, sets = torch.zeros_like(z), torch.zeros_like(z), {}, KEPT if steps > len(views) else 0, self._drawn() if own else None
        order = torch.cat([torch.randperm(len(views), generator=torch.Generator().manual_seed(k)) for k in range(-(-steps // len(views)))]).tolist()[: steps]
        for k, j in enumerate(order):
            if j in kept:
                want, seen = kept[j][0].float() / 255, kept[j][1]
            else:
                want, seen = self._shown(views[j])
                room -= want.numel() + 4 * sum(len(i) for i, _ in seen)
                if room >= 0:
                    kept[j] = (want * 255).round().to(torch.uint8), seen
            rows, now = self.numbers(seen), self.corrections(z, seen)
            shown = s.dec[rows].float().add_(now[:, :48]).requires_grad_(True), s.geo[rows].add_(now[:, 48:]).requires_grad_(True)
            error = (draw(s.pos[rows], shown[1], views[j], shown[0]).clamp(0, 1) - want).pow(2).mean() / base
            by = torch.cat(torch.autograd.grad(error, shown), 1)
            del shown, error                                            # (a large scene's numbers stand here five times over)
            g = self.slope(by, now, seen)
            del by
            if own:
                seen = sets[k % len(sets)]
                rows, now = self.numbers(seen), self.corrections(z, seen)
                unit = self.unit[(~s.fea[rows]).long()]
                off = (now - torch.cat([s.own[rows].float() - s.dec[rows].float(), s.own_geo[rows] - s.geo[rows]], 1)) / unit
                g += self.slope(2 * own / now.numel() * off.clamp(-3, 3) / unit, now, seen)
            if price:
                g += price / 8 * 2 / math.log(2) * z / (step * step + z * z)
            m.lerp_(g, 0.1)
            v.lerp_(g * g, 0.001)
            along = min(1.0, (k + 1) / max(1.0, rise * steps)) * 0.5 * (1 + math.cos(math.pi * max(0.0, (k + 1 - rise * steps) / ((1 - rise) * steps))))
            z -= along * lr * (m / (1 - 0.9 ** (k + 1))) / ((v / (1 - 0.999 ** (k + 1))).sqrt() + 1e-12)
        return z
