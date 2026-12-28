"""Heads that are shown nothing of FM, the trained context model: how much of it is still needed once a head reads the scene's own decoded rows (docs/experiments/E099_fcgs_without_fm.md).

`-FM` at the end of an arm's name (`VPADKGL.att+AT-FM`, `FAKG.att-FM`) is the head of that name (gsclab.fcgs_refined_train's), which sees in the place of

    FM's mixture (m, ls, lw)           one mixture a channel, the same for every row of every scene (`fit`: of the training scenes' symbols). Its mean and width are the units the head
                                       measures symbols in, as FM's were
    FM's representation (y)            zeros
    FM's errors at the candidates      the candidates' symbols off the channel's mean, in the channel's width
    what E084's head made of FM's      half the channel's width, an even share, equal weights

It keeps what stands in the stream and in the positions: the decoded symbols and colours of the candidates, the row's own channels decoded before, the lie of the points, the stage and the
channel. The row files of a run whose arms all go without FM are held without what nobody reads (UNREAD, more than half of their bytes).

    python -m gsclab.fcgs_without_fm marginals <folder of row files> <out.pt>
    python -m gsclab.launch --exp E099 --name train/seed0 --module gsclab.fcgs_without_fm --config configs/fcgs/e099.yaml -- mode=train arms=... marginals=<out.pt>
    python -m gsclab.launch --exp E099 --name scenes/seed0 --module gsclab.fcgs_without_fm --config configs/fcgs/e099.yaml -- mode=scenes scene_set=heldout100f@5/10 checkpoint=... arms=...
    (gsclab.fcgs_final's measurement of whole scenes with the heads of such a checkpoint; `@5/10`: the 5th scene by its name and every tenth after it)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

from . import fcgs_combined_train as CT
from . import fcgs_error_train as ET
from . import fcgs_memory_train as T
from . import fcgs_passes
from . import fcgs_refined_train as RT
from .fcgs_combined_reader import CombinedReader
from .fcgs_error_memory import FAR, FLOOR, LIVE, REP, STREAMS, TOP, bin_mass, moments
from .fcgs_memory import NEAR
from .fcgs_refined_reader import RefinedReader

MARK = "-FM"
COMPONENTS = 4                                                         # of a channel's mixture, as many as FM has
UNREAD = ("y", "e", "lk", "lw_all")
_loaded = ET.loaded


def hidden(f: dict, m: torch.Tensor, ls: torch.Tensor, lw: torch.Tensor, groups: int) -> dict:
    """The features with a mixture [C, K] per channel in FM's place, and with nothing else that FM or E084's head had a part in (they may be missing in f)."""
    v = f["v"]
    n, C = v.shape[0], m.shape[0]
    m, ls, lw = (t.expand(n, -1, -1) for t in (m, ls, lw))
    mu, lp = moments(m, ls, lw)
    even = lambda size, *shape: torch.full((), -math.log(size), dtype=lp.dtype, device=v.device).expand(*shape)     # noqa: E731
    none = torch.zeros((), dtype=lp.dtype, device=v.device)
    stats = f["stats"].clone()
    stats[..., :2] = 0                                                 # (the entropy and the largest of E084's weights)
    return {**f, "m": m, "ls": ls, "lw": lw, "y": none.expand(n, groups, REP), "e": (v - mu[:, None]).clamp(-FAR, FAR), "lk": lp[:, None].expand_as(v),
            "A": none.expand(n, C), "h": 0.5 * torch.exp(lp).clamp_min(0.5), "top": torch.arange(TOP, device=v.device).expand(n, groups, TOP),
            "logw": even(TOP, n, groups, TOP), "lw_all": even(NEAR, n, groups, NEAR), "stats": stats}


class WithoutFM:
    """In front of a reader's class: it reads the features through `hidden`."""

    def takes(self, m: torch.Tensor, ls: torch.Tensor, lw: torch.Tensor) -> None:
        for name, value in (("own_m", m), ("own_ls", ls), ("own_lw", lw)):
            assert value.shape == (self.C, COMPONENTS), (name, tuple(value.shape))
            self.register_buffer(name, value.detach().float().clone())

    def shown(self, f: dict) -> dict:
        return super().shown(hidden(f, self.own_m, self.own_ls, self.own_lw, len(self.by_group.here)))


class CombinedWithoutFM(WithoutFM, CombinedReader):
    pass


class RefinedWithoutFM(WithoutFM, RefinedReader):
    pass


def marginals_of(cfg: dict, stream: str) -> tuple:
    """The channels' mixtures (m, ls, lw) [C, 4] of the run (`marginals`, written by `fit`); a run that names no file gets unit Gaussians. A file that is named and gone is an error: a
    checkpoint brings its own mixtures, a head that starts untaught inside a scene has them from here."""
    path = cfg.get("marginals")
    if path:
        got = torch.load(path, map_location="cpu", weights_only=True)["mixtures"][stream]
        return got["m"], got["ls"], got["lw"]
    C = len(LIVE[stream])
    return torch.zeros(C, COMPONENTS), torch.zeros(C, COMPONENTS), torch.full((C, COMPONENTS), -math.log(COMPONENTS))


def reader_of(name: str, stream: str, memory: str, seed: int, cfg: dict):
    """fcgs_refined_train.reader_of; a name ending in MARK is that head without FM (its weights start as the other's do)."""
    if not name.endswith(MARK):
        return RT.reader_of(name, stream, memory, seed, cfg)
    r = RT.reader_of(name.removesuffix(MARK), stream, memory, seed, cfg)
    r.__class__ = {CombinedReader: CombinedWithoutFM, RefinedReader: RefinedWithoutFM}[type(r)]
    r.takes(*marginals_of(cfg, stream))
    return r


def plys_of(name: str) -> list[Path]:
    """fcgs_final.plys_of; `<set>@<first>/<step>`: of the set's scenes in the order of their names the first-th (counted from 1) and every step-th after it."""
    from . import fcgs_final

    name, _, draw = name.partition("@")
    plys = fcgs_final.SETS(name)
    if not draw:
        return plys
    first, step = map(int, draw.split("/"))
    return sorted(plys, key=T.scene_id)[first - 1 :: step]


def light(path: Path, *args, **kw) -> dict:
    """fcgs_error_train.loaded without what no head without FM reads (FM's own mixture and E084's part stay: the measurement asks for their bits)."""
    item = _loaded(path, *args, **kw)
    for s in STREAMS:
        for k in UNREAD:
            item[s]["f"].pop(k, None)
    return item


# ---------------------------------------------------------------- the channels' mixtures

def fitted(x: torch.Tensor, steps: int = 1500) -> tuple:
    """(m, ls, lw) [C, COMPONENTS]: every channel's mixture that codes its symbols x [rows, C] in the fewest bits, and those bits a symbol [C]. From two starts (components of growing
    width at the median; narrower ones along the quantiles) by Adam on the masses of the symbols' bins, all channels at once; each keeps its better one."""
    low, C = int(x.min()), x.shape[1]
    values = torch.arange(low, int(x.max()) + 1, dtype=torch.float64)                              # [B]
    p = torch.stack([torch.bincount(x[:, c].long() - low, minlength=len(values)) for c in range(C)]).double() / len(x)            # [C, B]
    mean = p @ values
    std = (p @ values ** 2 - mean ** 2).clamp_min(0).sqrt().clamp_min(0.3)
    at = torch.cumsum(p, 1)
    quantiles = lambda *q: values[torch.searchsorted(at, torch.tensor(q, dtype=at.dtype).expand(C, -1).contiguous()).clamp(max=len(values) - 1)]     # noqa: E731 - [C, len(q)]
    place = lambda v: (v - mean[:, None]) / std[:, None]                                           # noqa: E731
    even = [(k + 0.5) / COMPONENTS for k in range(COMPONENTS)]
    u = torch.stack([place(quantiles(0.5)).expand(C, COMPONENTS), place(quantiles(*even))]).clone().requires_grad_(True)          # [2, C, 4]: places in the channel's widths
    s = torch.stack([torch.linspace(-2.0, 1.0, COMPONENTS, dtype=torch.float64).expand(C, -1), torch.full((C, COMPONENTS), -math.log(2.0), dtype=torch.float64)]).clone().requires_grad_(True)
    a = torch.zeros(2, C, COMPONENTS, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([u, s, a], lr=0.03)
    turn = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0)
    mixture = lambda: (mean[:, None] + std[:, None] * u, (torch.log(std)[:, None] + s).clamp(-3, 8), torch.log_softmax(a, -1))    # noqa: E731

    def bits() -> torch.Tensor:                                        # [2, C]
        m, ls, lw = (v[..., None, :] for v in mixture())
        return -(p * torch.log2((lw.exp() * bin_mass(values[:, None], m, ls.exp())).sum(-1).clamp_min(1e-30))).sum(-1)

    for _ in range(steps):
        opt.zero_grad()
        bits().sum().backward()
        opt.step()
        turn.step()
    with torch.no_grad():
        got = bits()
        best = got.argmin(0)
        return (*(v[best, torch.arange(C)].float() for v in mixture()), got.min(0).values)


def symbols_of(folder: Path) -> dict:
    """{stream: the drawn symbols [rows, C] of every file} (read by themselves: 0.2 s a file of 0.4 GB)."""
    out = {s: [] for s in STREAMS}
    for path in sorted(folder.glob("*.pt")):
        item = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
        for s in STREAMS:
            out[s].append(item[s]["x"].clone())
        del item
    return {s: torch.cat(v) for s, v in out.items()}


def fit(folder: Path, out: Path, steps: int = 1500) -> dict:
    """Writes the channels' mixtures of the row files in `folder` (every part counts as much as in a training: by its drawn rows)."""
    mixtures, spent = {}, {}
    for s, x in symbols_of(folder).items():
        *got, bits = fitted(x, steps)
        mixtures[s], spent[s] = dict(zip(("m", "ls", "lw"), got)), bits.tolist()
        print(f"{s}: {len(x):,} rows, {sum(spent[s]):.2f} bits a row", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"mixtures": mixtures, "bits": spent, "folder": str(folder)}, out)
    return spent


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[0] == "marginals":
        fit(Path(argv[1]), Path(argv[2]))
        return 0
    cfg = T.load_config(argv[0], argv[1:])
    without = [a.strip().partition("@")[0].endswith(MARK) for a in str(cfg["arms"]).split(",")]
    assert not any(without) or cfg["mode"] != "train" or Path(cfg["marginals"]).exists(), "the channels' mixtures first (marginals)"
    if cfg["mode"] != "train":                                         # whole scenes, still or learning (`@`), as gsclab.fcgs_final measures them
        from . import fcgs_final

        fcgs_final.reader_of, fcgs_final.plys_of = reader_of, plys_of
        return fcgs_final.main(argv)
    CT.reader_of, fcgs_passes.answer = reader_of, RT.answer
    if all(without):
        ET.loaded = light
    return CT.main(argv)


__all__ = ["FLOOR", "MARK", "UNREAD", "fit", "fitted", "hidden", "light", "marginals_of", "plys_of", "reader_of"]

if __name__ == "__main__":
    raise SystemExit(main())
