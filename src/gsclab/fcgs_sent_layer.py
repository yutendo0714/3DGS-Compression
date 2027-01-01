"""The restorer's last layer solved anew by the encoder for each scene, and sent (docs/experiments/E103_restored_values.md).

What a network that all scenes share (gsclab.fcgs_restorer) cannot know is how this scene's decoded numbers err, and the decoder cannot learn it: the true numbers never arrive there. The encoder has them. It
takes what the network's last layer reads of every row (its features h, and a 1) as given and looks for the matrices that make the pictures of the decoded scene most like those of the uncompressed one,
seen by the training views' cameras (renderings, no photographs):

    a row's correction = the shared network's + h D,     D = turn ((Z + Z_box) size)

for the 48 colours and the 8 numbers of the geometry (opacity, log scales, rotation; the rounding of a row's geometry cannot be told from the row, but what all of them do to the pictures can be made good).
One matrix a path for the whole scene, Z, and what every one of `many` boxes of the space adds to it, Z_box: what is sent can grow with the scene, as what a point of the pictures' error is worth does.
`turn`: axes in which the features are of one size and do not go together. The network brings them with it (`axes`, measured once on training scenes): axes from the scene's own rows could come out turned
or mirrored on another machine. `size`: the size of what the coding took, column by column. The feq path's colours stay inside half of their step, all other corrections within MOST units (`bounded`):
without that, rows at which the training views hardly look are thrown far off. Z is rounded, in steps of its own for every column of every matrix, and written (gsclab.table_coder): some thousand bytes a
matrix. What the rounding takes away is led to where no picture looks (`rounded`), and how fine it is, the encoder decides by what the bytes are worth (`Layer.sent`).

The training views leave something open: a row that is small in all of them can be large in another, and there the corrected picture can stand farther from the uncompressed scene's than the decoded one did.
It need not be worse for that: such views show a few rows close to the camera that the training views have never judged, and the uncompressed scene is itself wrong there; the corrected picture stood closer to
the photograph. Cameras between the training views (`along_the_way`) teach the solution those errors of the uncompressed scene, too: the test photographs gain less by it. A second voice (`own`), the distance
of the rows' corrections from their true ones, every row counted alike, holds such rows back and costs the other views something. So the solution looks at the training views alone, at each of them some times.

    Layer(s, net, many)             the features of a decoded scene's rows along the axes, path by path and box by box, in 8 bits each (a scene of five million Gaussians has them five hundred times over)
    layer.solve(views, steps, ...)  Z step by step, one training view a step (corrections, picture and the way back from it in a few kernels of our own: gsclab.fcgs_layer_step, gsclab.fcgs_way_back)
    layer.sent(Z, views, size)      the bytes to send, in the steps that pay best for a file of this size
    layer.matrices(Z)               D as the network's forward takes it (`change`; for a scene without boxes)
    rounded(Z, levels, led)         Z in whole numbers of these steps (`levels_of`), what is lost led away (`followers`)
    written(numbers, levels)        their bytes; read(codes, F): Z as they give it back
"""
from __future__ import annotations

import dataclasses
import math
from functools import partial

import numpy as np
import torch

AT_ONCE = 1 << 17                                    # rows a product takes
LEAST = 1e-4                                         # an axis along which the features spread less than this share of the most (their squares) is not stretched to the size of the others: what it shows is rounding
MOST = 1.5                                           # units of the coding's error within which the corrections stay
KEPT = 1 << 30                                       # bytes for the uncompressed scene's pictures (32 bits a pixel: `packed`) and the rows that they show, so that they need not be drawn again
FINE = 16                                            # the features along the axes, which are of size 1, are kept in so many parts of 1 and end at 127 of them: what is lost is a thousandth of the corrections
DRAWS, DRAWN = 32, 1 << 16                           # sets of rows for the second voice, and rows a set
EVEN, HELD = 48, 0.005                                  # pixels a side of the squares whose mean errors go back to the numbers weakened (`uneven`), and what is left of them at a walk's beginning
WEAK = 0.1                                              # of the root mean square of a matrix's slopes: what stands beside each number's own where it is paced by them (Layer.solve)
POWER = 0.26                                         # what a share of the pictures' error is worth: over FCGS's three rates the size of the files that the learnt head writes goes with the power -0.26 of the loss of
                                                     # PSNR against the photographs (E094's records, the official 100 scenes: 20.05, 16.05, 12.42 MiB; 0.077, 0.175, 0.479 dB; FCGS's own files: -0.30)
GROUP, KIND = np.r_[np.arange(48) // 3, 16: 24], np.r_[np.repeat([0, 1, 2, 3], [3, 9, 15, 21]), np.full(8, 4)]              # columns that the coder takes for neighbours of each other, and for alike


def uneven(off: torch.Tensor, share: float) -> torch.Tensor:
    """A picture's error [3, H, W] with the means of its squares of EVEN pixels a side cut to HELD^(1 - share) of what they are, `share` of the walk done: all of the error at the end.

    A box's numbers move all of its rows at once, so the picture answers a step the more strongly the longer the waves of its error are: on a scene of 0.3 million Gaussians an error of a wavelength of 64 pixels
    more than 200 times as strongly as one of 8, one of 512 about 30 times as strongly as that. No pace suits them all, and the long waves are most of the error. With these held back at first (and the shorter
    memory of the squares in Layer.solve) 1,200 steps came nearly as far as 4,800 had (hand_probes/E103/e103_newton.py). Reconstruction from projections filters what it projects back for the same reason."""
    H, W = off.shape[1:]
    means = torch.nn.functional.avg_pool2d(off[None], EVEN, ceil_mode=True).repeat_interleave(EVEN, 2).repeat_interleave(EVEN, 3)[0, :, :H, :W]
    return off - (1 - HELD ** (1 - share)) * means


def packed(picture: torch.Tensor) -> torch.Tensor:
    """A picture [3, H, W] of values from 0 to 1 in 32 bits a pixel [H, W], 11 for red and green and 10 for blue. (With 8 for each what is lost is a fifth to a third of the squared error that FCGS's finest rate
    leaves in the small scenes' pictures, and more than what is left of it at a solution's end.)"""
    r, g, b = ((v * most).round().int() for v, most in zip(picture, (2047, 2047, 1023)))
    return r << 21 | g << 10 | b


def unpacked(p: torch.Tensor) -> torch.Tensor:
    return torch.stack([(p >> 21 & 2047).float() / 2047, (p >> 10 & 2047).float() / 2047, (p & 1023).float() / 1023])


def levels_of(asked: torch.Tensor, step: float) -> torch.Tensor:
    """Steps for Z's integers, a column of a matrix each, as whole numbers [cells, 2, 56]: 2^(level / 4 - 16). Their geometric mean over the boxes' matrices (or the scene's, where it is the only one) is `step`.
    A number's rounding error costs its square times how much the pictures ask of the number, and for that stand the mean squares of the slopes by it (`Layer.solve`'s `asked` [cells, 2, 56]): the more, the
    finer. By the rule for many small numbers the steps go with their power -1/2; with -3/8 the same bytes come a little farther (most of these numbers are rounded to 0 or 1)."""
    way = -0.375 * asked.double().clamp_min(max(1e-30, asked.max().item() * 1e-12)).log2()
    way = (way - way[len(way) > 1:].mean()).clamp(-5, 5)
    return (4 * (way + math.log2(step) + 16)).round().int().clamp(0, 127)


def steps_at(levels: torch.Tensor) -> torch.Tensor:
    """[cells, 2, 1, 56]: the steps that these levels stand for."""
    return torch.exp2(levels.double() / 4 - 16).float()[:, :, None]


def followers(ties: torch.Tensor, damp: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
    """For `rounded`, from how the pictures tie a box's features to each other, `ties` [boxes, 2, F, F] (the mean products of the slopes by its matrices, feature by feature): [2 x boxes, F] the features in the
    order in which they are rounded, those that the pictures ask most of first; and [2 x boxes, F, F] what an error of 1 at the j-th of them asks of those after it (Optimal Brain Quantization's way,
    arXiv 2208.11580, and GPTQ's, 2210.17323: from the inverse of the ties, with a share of their mean size put on the diagonal)."""
    asked = ties.diagonal(dim1=2, dim2=3).flatten(0, 1)
    order, rows = asked.argsort(1, descending=True), []
    for h, i, size in zip(ties.flatten(0, 1).split(16), order.split(16), asked.split(16)):              # (some at a time: they are taken in double precision)
        h = h.gather(1, i[:, :, None].expand_as(h)).gather(2, i[:, None].expand_as(h)).double()
        h.diagonal(dim1=1, dim2=2).add_(damp * size.double().mean(1, keepdim=True).clamp_min(1e-30))
        h = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
        rows.append((h / h.diagonal(dim1=1, dim2=2)[:, :, None]).float())
    return order, torch.cat(rows)


def rounded(z: torch.Tensor, levels: torch.Tensor, led: tuple | None = None) -> torch.Tensor:
    """Z in whole numbers of its steps. led (`followers`): not each number to the nearest, but feature after feature, and what one's numbers lose is made good in those still to come, as far as these can. A box
    has fewer directions that the pictures ask for than features, so most of what is lost ends where nobody looks. What the scene's own matrix loses goes to the boxes'."""
    steps = steps_at(levels).to(z.device)
    if led is None:
        return (z / steps).round()
    scene = (z[:1] / steps[:1]).round() if len(z) > 1 else None
    x, by = (z, steps) if scene is None else (z[1:] + z[:1] - scene * steps[:1], steps[1:])
    (order, asks), F = led, z.shape[2]
    i = order[:, :, None].expand(-1, -1, 56)
    x, by = x.flatten(0, 1).gather(1, i), by.flatten(0, 2)
    q = torch.empty_like(x)
    for j in range(F):
        q[:, j] = (x[:, j] / by).round()
        if j + 1 < F:
            x[:, j + 1:] -= asks[:, j, j + 1:, None] * (x[:, j] - q[:, j] * by)[:, None]
    q = torch.empty_like(q).scatter_(1, i, q).view(-1, 2, F, 56)
    return q if scene is None else torch.cat([scene, q])


def written(numbers: torch.Tensor, levels: torch.Tensor) -> bytes:
    """`rounded` Z [1 (+ many), 2, F, 56] in bytes: how many boxes (a power of two), the levels (`levels_of`), the whole numbers."""
    from . import table_coder

    common, way = int(levels.double().mean().round()), levels.cpu().numpy()[:, :, None]
    first = table_coder.write(way - common, GROUP, KIND)
    return bytes([max(1, len(numbers) - 1).bit_length() - 1, common]) + len(first).to_bytes(3, "little") + first + table_coder.write(numbers.int().cpu().numpy(), GROUP, KIND)


def read(codes: bytes, F: int, device="cuda") -> torch.Tensor:
    from . import table_coder

    many, common, first = 1 << codes[0], codes[1], int.from_bytes(codes[2: 5], "little")
    cells = 1 + many * (many > 1)
    levels = torch.from_numpy(table_coder.read(codes[5: 5 + first], (cells, 2, 1, 56), GROUP, KIND) + common)[:, :, 0]
    return torch.from_numpy(table_coder.read(codes[5 + first:], (cells, 2, F, 56), GROUP, KIND)).to(device) * steps_at(levels).to(device)


def many_for(rows: int, F: int, each: float, most: int = 150000) -> int:
    """How many boxes a scene of so many rows gets, whose last layer reads F numbers of a row: the largest power of two with which there are at least `each` rows for every row of the boxes' matrices, of which
    there are F a box (so a layer that reads less has more boxes, and all kinds may send about as much), and no more than `most` of these."""
    return 1 << int(math.log2(max(1.0, min(rows / each, most) / F)))


def boxes(pos: torch.Tensor, many: int) -> torch.Tensor:
    """[N]: in which of so many boxes of the space (a power of two) each row lies: halved again and again at the median along the side on which most of the rows are spread the widest. The decoder makes the same
    boxes from the same positions, by comparisons alone."""
    assert many >= 1 and many & (many - 1) == 0, many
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


class Axes:
    """The axes along which the walk sets its paces for matrices [boxes, 2, F, 56]: those in which the slopes seen so far do not go together, over the numbers (a turn a matrix) and over the features (a turn a
    path), as SOAP has them (arXiv 2409.11321). The rows that share a pixel tie many features and numbers to each other: along Z's own axes it takes about four times as many steps to come as far, and the
    numbers that no picture asks for wander more. Measured anew at the steps 32, 64, 128 ..., up to `until`."""

    def __init__(self, z: torch.Tensor, until: int):
        boxes, _, deep, wide = z.shape
        self.until, self.taken = until, 0
        self.by_number, self.by_feature = torch.zeros(boxes, 2, wide, wide, device=z.device), torch.zeros(1, 2, deep, deep, device=z.device)
        self.right, self.left = (torch.eye(a.shape[-1], device=z.device).expand_as(a) for a in (self.by_number, self.by_feature))

    def there(self, x: torch.Tensor) -> torch.Tensor:
        return self.left.transpose(2, 3) @ x @ self.right

    def back(self, x: torch.Tensor) -> torch.Tensor:
        return self.left @ x @ self.right.transpose(2, 3)

    def take(self, g: torch.Tensor) -> torch.Tensor:
        """A step's slope along the axes that hold from now on."""
        self.taken += 1
        if self.taken <= self.until:
            self.by_number += g.transpose(2, 3) @ g
            self.by_feature += (g @ g.transpose(2, 3)).sum(0, keepdim=True)
            if self.taken >= 32 and self.taken & (self.taken - 1) == 0:
                self.right, self.left = (self._turn(a) for a in (self.by_number, self.by_feature))
        return self.there(g)

    @staticmethod
    def _turn(a: torch.Tensor) -> torch.Tensor:
        return torch.linalg.eigh((a / a.diagonal(dim1=2, dim2=3).sum(-1).clamp_min(1e-30)[..., None, None]).double())[1].float()


class Layer:
    """What is sent for one scene: Z [1, 2, F, 56], with boxes [1 + many, 2, F, 56]. The rows stand in an order of their own (`rows`, `features`); some of them are named (`seen`) by their places there,
    ascending, and where each path's boxes end among these."""

    def __init__(self, s, net, many: int = 1):
        self.s, self.many, self.unit, self.step, self.turn = s, many, net.sizes(s.rate), net.step[s.rate], net.axes[s.rate]
        self.stride = float(self.step)
        self.asked, self.ties = torch.ones(1 + many * (many > 1), 2, 56, device=self.turn.device), None    # (measured by `solve`: `levels_of`, `followers`)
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

    @torch.no_grad()
    def sent(self, z: torch.Tensor, views: list, size: float, steps: tuple) -> tuple[bytes, list]:
        """Z's bytes in the steps (`levels_of`, for one of these means) that pay best for a scene whose file has `size` bytes without them; and what every mean came to: [step, share of the decoded pictures'
        error that is left in these views (their geometric mean), bytes]. FCGS's own rate, too, buys less error for more bytes; so bytes and error are weighed as it weighs them: the file with what is sent
        would need (size + bytes) x share^POWER bytes to err as much at another rate without it, up to a factor, and that is made least."""
        from .fcgs_restorer import draw

        s, tried, best, led = self.s, [], None, None if self.ties is None else followers(self.ties)
        wants = [draw(s.pos, s.own_geo, v, s.own.float()).clamp(0, 1) for v in views]                     # (not in 8 bits: at the finest rate their rounding would count)

        def off(geo: torch.Tensor, colours: torch.Tensor) -> torch.Tensor:
            return torch.stack([(draw(s.pos, geo, v, colours).clamp(0, 1) - w).pow(2).mean() + 1e-9 for v, w in zip(views, wants, strict=True)]).log().mean()
        plain = off(s.geo, s.dec.float())
        for step in steps:
            levels = levels_of(self.asked, step)
            codes = written(rounded(z, levels, led), levels)
            d = self.corrections(read(codes, z.shape[2], z.device))
            share = (off(s.geo + d[:, 48:], s.dec.float().add_(d[:, :48])) - plain).exp().item()
            tried.append([step, round(share, 5), len(codes)])
            cost = (size + len(codes)) * share ** POWER
            if best is None or cost < best[0]:
                best = cost, codes
        return best[1], tried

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
        """`_walk`, and once more with more room wherever the tiles' lists of some view grew past what its first picture had given them (some Gaussians were passed over there)."""
        for spare in (1.5, 4.0, 16.0):
            there = self._walk(views, steps, lr, base, z, rise, own, spare)
            if there is not None:
                return there
        raise RuntimeError("the tiles' lists of some view grew to more than 16 times what they were at its first visit (gsclab.fcgs_way_back.Eye)")

    def _walk(self, views: list, steps: int, lr: float, base: float, z: torch.Tensor | None, rise: float, own: float, spare: float) -> torch.Tensor | None:
        """Z moved along axes of the slopes' own (`Axes`), each number there paced by the running mean of its slope's squares (Adam without a running mean of the slopes), a view a step, along the slope of the picture's squared error against the uncompressed scene's (at first without its even parts: `uneven`), in units of
        `base` (gsclab.fcgs_restorer.decoder_error), and of own x the mean squared distance of drawn rows' corrections (`_drawn`) from their true ones, in units of the coding's error (where one is more than 3 off
        it pulls as at 3). On the last round of the views the slopes for noise in the place of the pictures' errors are taken, too: what they are on the mean, `asked` by the columns and `ties` between the
        features, is how much an error of Z's numbers would be seen (the Gauss-Newton matrix), for `sent`."""
        from .fcgs_layer_step import slope
        from .fcgs_way_back import Eye

        s, z, eyes, crowded = self.s, self.none() if z is None else z.clone(), {}, torch.zeros(1, dtype=torch.bool, device=self.turn.device)
        v, kept, room, sets, axes = torch.zeros_like(z), {}, KEPT if steps > len(views) else 0, self._drawn() if own else None, Axes(z, steps // 2)
        asked, ties, gen = torch.zeros(len(z), 2, 56, device=z.device), torch.zeros(2 * self.many, z.shape[2], z.shape[2], device=z.device), torch.Generator(z.device).manual_seed(0)
        order = torch.cat([torch.randperm(len(views), generator=torch.Generator().manual_seed(k)) for k in range(-(-steps // len(views)))]).tolist()[: steps]
        for k, j in enumerate(order):
            if j not in eyes:
                eyes[j] = Eye(views[j], z.device, spare)
            want, seen = (unpacked(kept[j][0]), kept[j][1]) if j in kept else self._shown(views[j])
            noise = torch.randint(0, 2, want.shape, generator=gen, device=z.device).float() - 0.5 if k >= steps - len(views) else None
            g, lit, more, *here = slope(self, z, eyes[j], want, seen, 2 / (want.numel() * base), partial(uneven, share=k / steps), noise)
            crowded |= more
            if here:
                here = here[0]
                asked += here.pow(2).sum(2)
                here = here[self.many > 1:].flatten(0, 1)
                ties.baddbmm_(here, here.transpose(1, 2))
            if j not in kept and room > 0:                              # (a row without light in this view is hidden by others: it is not drawn at the view's next visits)
                seen = self._named(seen[0][lit])
                room -= 4 * (want[0].numel() + len(seen[0]))
                if room >= 0:
                    kept[j] = packed(want), seen
            if own:
                seen = sets[k % len(sets)]
                rows, now = self.numbers(seen), self.corrections(z, seen)
                unit = self.unit[(~s.fea[rows]).long()]
                off = (now - torch.cat([s.own[rows].float() - s.dec[rows].float(), s.own_geo[rows] - s.geo[rows]], 1)) / unit
                g += self.slope(2 * own / now.numel() * off.clamp(-3, 3) / unit, now, seen)
            g = axes.take(g)
            v.lerp_(g * g, 0.05)                                        # (right after new axes these are still the squares along the old ones, which are not far; with a longer memory they would lag behind: the
                                                                        #  slopes shrink on the way)
            pace = min(1.0, (k + 1) / max(1.0, rise * steps)) * 0.5 * (1 + math.cos(math.pi * max(0.0, (k + 1 - rise * steps) / ((1 - rise) * steps))))
            root = (v / (1 - 0.95 ** (k + 1))).sqrt()                   # (paced by these alone the numbers that no picture shows wander as far as the others move, and are sent: 30 % more bytes for the same error)
            root += WEAK * root.pow(2).mean((2, 3), keepdim=True).sqrt() + 1e-30
            z -= pace * lr * axes.back(g / root)
        self.asked, self.ties = asked, ties.view(self.many, 2, *ties.shape[1:])
        return None if crowded else z
