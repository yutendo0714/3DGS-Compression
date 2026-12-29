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

The training views leave something open: a row that is small in all of them can be large in another, and there the corrected picture can stand farther from the uncompressed scene's than the decoded one did.
It need not be worse for that: such views show a few rows close to the camera that the training views have never judged, and the uncompressed scene is itself wrong there; the corrected picture stood closer to
the photograph. Cameras between the training views (`along_the_way`) teach the solution those errors of the uncompressed scene, too: the test photographs gain less by it. A second voice (`own`), the distance
of the rows' corrections from their true ones, every row counted alike, holds such rows back and costs the other views something. So the solution looks at the training views alone, at each of them some times.

    Layer(s, net, many)             the features of a decoded scene's rows along the axes, path by path and box by box, in 8 bits each (a scene of five million Gaussians has them five hundred times over)
    layer.solve(views, steps, ...)  Z by Adam, one training view a step (corrections, picture and the way back from it in a few kernels of our own: gsclab.fcgs_layer_step, gsclab.fcgs_way_back)
    layer.matrices(Z)               D as the network's forward takes it (`change`; for a scene without boxes)
    written(Z, step, box_step)      the bytes that are sent (the boxes' own matrices may be coarser); read(codes, F): Z as they give it back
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
STEPS = 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1   # of Z's integers: a byte says which
GROUP, KIND = np.r_[np.arange(48) // 3, 16: 24], np.r_[np.repeat([0, 1, 2, 3], [3, 9, 15, 21]), np.full(8, 4)]              # columns that the coder takes for neighbours of each other, and for alike


def written(z: torch.Tensor, step: float, box_step: float | None = None) -> bytes:
    """Z [1 (+ many), 2, F, 56]: the integers' step, how many boxes, the step of the boxes' own matrices (each acts on a part of the rows alone: it may be coarser), and the integers."""
    from . import table_coder

    kinds = [STEPS.index(v) for v in (step, step if box_step is None else box_step)]
    return bytes([kinds[0], max(1, len(z) - 1), kinds[1]]) + table_coder.write((z / _steps(kinds, len(z), z.device)).round().int().cpu().numpy(), GROUP, KIND)


def read(codes: bytes, F: int, device="cuda") -> torch.Tensor:
    from . import table_coder

    many = codes[1]
    cells = 1 + many * (many > 1)
    return torch.from_numpy(table_coder.read(codes[3:], (cells, 2, F, 56), GROUP, KIND)).to(device) * _steps((codes[0], codes[2]), cells, device)


def _steps(kinds: tuple, cells: int, device) -> torch.Tensor:
    """[cells, 1, 1, 1]: the integers' steps, matrix by matrix."""
    return torch.tensor([STEPS[kinds[0]]] + [STEPS[kinds[1]]] * (cells - 1), device=device)[:, None, None, None]


def many_for(rows: int, a_box: float, most: int = 64) -> int:
    """How many boxes a scene of so many rows gets: the largest power of two that leaves each at least `a_box` rows."""
    return max(1, min(most, 1 << int(math.log2(max(1.0, rows / a_box)))))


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
def features(s, net, most: int | None = None, turn: torch.Tensor | None = None, box: torch.Tensor | None = None, many: int = 1) -> tuple[torch.Tensor, list, torch.Tensor, torch.Tensor]:
    """The rows [n], those of the fea path first, inside a path box by box (box [N]: in which of so `many` each lies); where each such part ends, [2 x many] numbers; what the network's last layer reads of the rows [n, F]
    (fp16), a 1 behind it; and [N, 56] (fp16) what the network's own last layer makes of it, not yet `bounded`. most: only so many rows a path, evenly drawn (the others' are 0). turn: the features along
    these axes instead (`along`)."""
    from .fcgs_restorer import Asked, pieces

    device = s.pos.device
    part = (~s.fea).long() * many + (0 if box is None else box)
    rows = part.argsort(stable=True)
    ends = torch.bincount(part, minlength=2 * many).cumsum(0).tolist()
    if most:
        kept = [r[:: -(-len(r) // most)] if len(r) > most else r for r in (rows[: ends[many - 1]], rows[ends[many - 1]:])]
        rows, ends = torch.cat(kept), [len(kept[0]), len(rows)]
    x = torch.ones(len(rows), net.last[-1].in_features + 1, dtype=torch.half if turn is None else torch.int8, device=device)
    first = torch.zeros(len(s.pos), 56, dtype=torch.half, device=device)
    with Asked(net) as read_, torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
        for p, here in enumerate((slice(0, ends[many - 1]), slice(ends[many - 1], ends[-1]))):
            for i, y in zip(rows[here].split(pieces(net)), x[here].split(pieces(net))):
                shown = s.shown(net, i)
                net(*shown)
                got = read_.pop()
                first[i] = net.by_itself(got, *shown[1:3]).half()
                if turn is None:
                    y[:, :-1] = got.half()
                else:
                    with torch.autocast(device.type, enabled=False):
                        y.copy_(along(torch.nn.functional.pad(got, (0, 1), value=1.0), turn[p]))
    return rows, ends, x, first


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
    """What is sent for one scene: Z [1, 2, F, 56], with boxes [1 + many, 2, F, 56]. The rows stand in an order of their own (`rows`, `features`); some of them are named (`seen`) by their places there,
    ascending, and where each path's boxes end among these."""

    def __init__(self, s, net, many: int = 1):
        self.s, self.many, self.unit, self.step, self.turn = s, many, net.sizes(s.rate), net.step[s.rate], net.axes[s.rate]
        self.stride = float(self.step)
        measured = bool(self.turn.any())
        self.rows, self.ends, self.x, self.first = features(s, net, turn=self.turn if measured else None, box=boxes(s.pos, many) if many > 1 else None, many=many)
        self.fea, self.cuts = self.ends[many - 1], torch.tensor(self.ends, dtype=torch.int32, device=self.rows.device)
        self.short = (torch.half, torch.bfloat16) if self.rows.is_cuda else (torch.float, torch.float)               # (for the products: the features have 8 bits; the slopes are of any size)
        if not measured:                                                # (no axes from training scenes yet: the scene's own)
            paths = self.x.split([self.fea, len(self.x) - self.fea])
            self.turn = torch.stack([axes_of(moment(h)) if len(h) else torch.zeros_like(self.turn[0]) for h in paths])
            self.x = torch.cat([along(y.float(), turn) for h, turn in zip(paths, self.turn) for y in h.split(AT_ONCE)])

    def none(self) -> torch.Tensor:
        return torch.zeros(1 + self.many * (self.many > 1), 2, self.turn.shape[1], 56, device=self.turn.device)

    def matrices(self, z: torch.Tensor) -> torch.Tensor:
        """D [2, F, 56], for the features as the network makes them."""
        assert self.many == 1
        return self.turn @ (z[0] * self.unit[:, None])

    def _pieces(self, seen: tuple | None):
        """(path, box, which of the rows asked for, their places), some thousands at a time."""
        a, places, ends = 0, *((None, self.ends) if seen is None else seen)
        for k, b in enumerate(ends):
            for c in range(a, b, AT_ONCE):
                here = slice(c, min(b, c + AT_ONCE))
                yield k // self.many, k % self.many, here, here if places is None else places[here]
            a = b

    def numbers(self, seen: tuple | None = None) -> torch.Tensor:
        """The rows [n] as `corrections` gives them for `seen`."""
        return self.rows if seen is None else self.rows[seen[0]]

    @torch.no_grad()
    def corrections(self, z: torch.Tensor, seen: tuple | None = None) -> torch.Tensor:
        """All rows' [N, 56]: the shared network's and the change. seen: only those of the seen rows."""
        rows, d, path = self.numbers(seen), (z[:1] + z[1:] if self.many > 1 else z).to(self.short[0]), torch.tensor([True, False], device=z.device)
        got = torch.empty(len(rows), 56, device=z.device)
        for p, g, here, places in self._pieces(seen):
            got[here] = bounded(self.first[rows[here]].float().addcmul_((self.x[places].to(self.short[0]) @ d[g, p]).float(), self.unit[p] / FINE), path[p], self.unit[p], self.step)
        if seen is not None:
            return got
        out = torch.empty_like(got)
        out[rows] = got
        return out

    @torch.no_grad()
    def slope(self, by_number: torch.Tensor, corrections: torch.Tensor, seen: tuple | None = None) -> torch.Tensor:
        """The slope by Z of what has the slope [n, 56] by the corrections (as they stand: `corrections`, of the same rows; the feq path's end is passed over)."""
        g = torch.zeros(self.many, 2, self.turn.shape[1], 56, device=self.turn.device)
        for p, box, here, places in self._pieces(seen):
            bent, where = slice(48, 56) if p else slice(0, 56), self.rows[here] if seen is None else here
            by = by_number[where] * self.unit[p]
            by[:, bent] *= 1 - (corrections[where][:, bent] / (MOST * self.unit[p, bent])).pow(2)
            g[box, p] += (self.x[places].to(self.short[1]).T @ by.to(self.short[1])).float()
        return (torch.cat([g.sum(0, keepdim=True), g]) if self.many > 1 else g) / FINE

    def _named(self, places: torch.Tensor) -> tuple:
        """Rows by their places (ascending), as `seen`."""
        return places, torch.searchsorted(places, self.cuts).tolist()

    @torch.no_grad()
    def _shown(self, view) -> tuple:
        """What the uncompressed scene shows from there [3, H, W], and its rows that stand in the picture (as `seen`)."""
        from .fcgs_restorer import draw

        want, radii = draw(self.s.pos, self.s.own_geo, view, self.s.own.float(), radii=True)
        return want.clamp(0, 1), self._named((radii > 0)[self.rows].nonzero()[:, 0].int())

    def _drawn(self) -> list:
        """DRAWS sets of DRAWN rows for the second voice, every row as likely as any other."""
        n = len(self.rows)
        i = torch.randint(n, (DRAWS, min(DRAWN, 4 * n)), generator=torch.Generator(self.turn.device).manual_seed(0), device=self.turn.device)
        return [self._named(v) for v in i.sort(1).values.int()]

    def solve(self, views: list, steps: int, lr: float, base: float, z: torch.Tensor | None = None, rise: float = 0.1, own: float = 0.0) -> torch.Tensor:
        """Z moved by Adam, a view a step, along the slope of the picture's squared error against the uncompressed scene's, in units of `base` (gsclab.fcgs_restorer.decoder_error), and of own x the mean squared
        distance of drawn rows' corrections (`_drawn`) from their true ones, in units of the coding's error (where one is more than 3 off it pulls as at 3)."""
        from .fcgs_layer_step import slope
        from .fcgs_way_back import Eye

        s, z, eyes, crowded = self.s, self.none() if z is None else z.clone(), {}, torch.zeros(1, dtype=torch.bool, device=self.turn.device)
        m, v, kept, room, sets = torch.zeros_like(z), torch.zeros_like(z), {}, KEPT if steps > len(views) else 0, self._drawn() if own else None
        order = torch.cat([torch.randperm(len(views), generator=torch.Generator().manual_seed(k)) for k in range(-(-steps // len(views)))]).tolist()[: steps]
        for k, j in enumerate(order):
            if j not in eyes:
                eyes[j] = Eye(views[j], z.device)
            want, seen = (kept[j][0].float() / 255, kept[j][1]) if j in kept else self._shown(views[j])
            g, lit, more = slope(self, z, eyes[j], want, seen, 2 / (want.numel() * base))
            crowded |= more
            if j not in kept and room > 0:                              # (a row without light in this view is hidden by others: it is not drawn at the view's next visits)
                seen = self._named(seen[0][lit])
                room -= want.numel() + 4 * len(seen[0])
                if room >= 0:
                    kept[j] = (want * 255).round().to(torch.uint8), seen
            if own:
                seen = sets[k % len(sets)]
                rows, now = self.numbers(seen), self.corrections(z, seen)
                unit = self.unit[(~s.fea[rows]).long()]
                off = (now - torch.cat([s.own[rows].float() - s.dec[rows].float(), s.own_geo[rows] - s.geo[rows]], 1)) / unit
                g += self.slope(2 * own / now.numel() * off.clamp(-3, 3) / unit, now, seen)
            m.lerp_(g, 0.1)
            v.lerp_(g * g, 0.001)
            along = min(1.0, (k + 1) / max(1.0, rise * steps)) * 0.5 * (1 + math.cos(math.pi * max(0.0, (k + 1 - rise * steps) / ((1 - rise) * steps))))
            z -= along * lr * (m / (1 - 0.9 ** (k + 1))) / ((v / (1 - 0.999 ** (k + 1))).sqrt() + 1e-12)
        assert not crowded, "the tiles' lists of some view grew by more than half since its first visit (gsclab.fcgs_way_back.Eye)"
        return z
