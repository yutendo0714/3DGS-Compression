"""The restorer of E103 (gsclab.fcgs_restorer) on a base that nobody trained: the numbers that SPZ's reader gives back (gsclab.spz_base says what SPZ is).

SPZ rounds every attribute to a fixed step. The harmonics of degrees 2 and 3 have the coarsest one, 0.125, which is wider than most of these numbers are large: nearly all come back as 0 or as one step, and most
of what the format costs in the pictures is lost there. The rows around a row were rounded, too, each at its own place in its step, so what they say together is finer than what any of them says alone.
The format lets its user choose how many bits the harmonics keep (sh1Bits, shRestBits): what the restorer calls rates are such choices here, `SETTINGS` (5.4: five bits for degree 1, four for the others, the
format's own choice; every bit less doubles the step).

Every Gaussian goes one way here (there is no path of an autoencoder): all rows are of the kind that FCGS calls fea, whose corrections bend at MOST units of the coding's error (about half a step where the
numbers fill their steps), column by column. A row's two sets of neighbours are the 32 nearest and the next 32. The restorer's own code is used as it stands; `install` puts this base in FCGS's place.

    python -m gsclab.launch --exp E104 --name ... --module gsclab.spz_restorer --config configs/fcgs/e103.yaml --output ... -- mode=train "rates='6.5,5.4,4.3'" units=... seed=0
    python -m gsclab.launch ... -- mode=curve scene_set=official scene=... "rates='7.6,6.5,5.4,4.3,3.2'"            # the format's own pictures at these settings, nothing corrected
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import fcgs_bridge as fb
from . import fcgs_restorer as R
from . import main_memory
from .fcgs_memory_train import load_config
from .fcgs_sent_layer import axes_of
from .fcgs_train import scene_id
from .paths import ROOT
from .spz_base import restored, symbols
from .spz_files import harmonics

AT_ONCE = 1 << 18                                    # rows that are rounded together (in double precision, on the processor)
OPAQUE = math.log(254.75 / 0.25)                     # the opacity's highest code stands for all above 254.5 / 255; its reader's 1 has no logit
FLAT = -10.0                                         # the smallest log scale that the format holds
SETTINGS = {7.6: (7, 6), 6.5: (6, 5), 5.4: (5, 4), 4.3: (4, 3), 3.2: (3, 2)}                                          # the bits of the harmonics of degree 1 and of the others


def given_back(xyz: torch.Tensor, fea: torch.Tensor, setting: tuple) -> tuple[torch.Tensor, torch.Tensor]:
    """What SPZ's reader gives for positions [n, 3] and attributes [n, 56] (fcgs_bridge.read_gaussians_cpu's columns) that were written with these bits."""
    pos, got = restored(symbols(xyz.numpy(), fea.numpy()))              # (the harmonics with the format's own choice)
    got[:, 3:48] = torch.from_numpy(((harmonics(fea[:, 3:48].numpy(), setting).astype(np.float64) - 128) / 128).astype(np.float32))
    return pos, got


class Rounded(R.Decoded):
    """A scene on the card as SPZ's reader gives it, its rows in the .ply's order."""

    def __init__(self, model, run, rate: int, xyz: torch.Tensor, fea: torch.Tensor, sets: int, device: str = "cuda"):
        n, self.rate = len(xyz), rate
        self.pos, self.dec, self.geo = torch.empty(n, 3, device=device), torch.empty(n, 48, dtype=torch.half, device=device), torch.empty(n, 8, device=device)
        self.fea, self.near = torch.ones(n, dtype=torch.bool, device=device), None
        self.own, self.own_geo = torch.empty_like(self.dec), torch.empty_like(self.geo)
        for a in range(0, n, AT_ONCE):
            x, f, here = xyz[a: a + AT_ONCE], fea[a: a + AT_ONCE], slice(a, min(n, a + AT_ONCE))
            pos, got = given_back(x, f, model)
            got[:, 48].clamp_(-OPAQUE, OPAQUE)
            true = f[:, 48:].clone()
            true[:, 1:4].clamp_(min=FLAT)                               # (thinner ones look the same, and are no error of the coding that could be made good)
            true[:, 4:] = nn.functional.normalize(true[:, 4:])          # (a rotation is the same at any length, and with the other sign)
            true[:, 4:] *= torch.where((true[:, 4:] * got[:, 52:]).sum(1, keepdim=True) < 0, -1.0, 1.0)
            self.pos[here], self.dec[here], self.geo[here] = pos.to(device), got[:, :48].half().to(device), got[:, 48:].to(device)
            self.own[here], self.own_geo[here] = f[:, :48].half().to(device), true.to(device)
        if sets:
            self.search(run, sets)

    def search(self, run, sets: int):
        near = R.nearest(run, self.pos, torch.arange(len(self.pos), device=self.pos.device), R.K if sets == 1 else 2 * R.K - 1)
        self.near = torch.cat([near[:, k * (R.K - 1): k * (R.K - 1) + R.K] for k in range(sets)], 1)                      # (the search gives 63 at most: the 32nd stands in both sets)


class Base:
    """gsclab.fcgs_bridge as the restorer's code asks it, with SPZ's settings where it has FCGS's networks."""

    FCGS_ROOT = ROOT / "outputs" / "E104" / "settings"                  # (the digest of the codec's weights belongs to the identity of a run that judges pictures: here a line of text a setting stands for them)

    def __getattr__(self, name):
        return getattr(fb, name)

    @staticmethod
    def codec(setting: float) -> tuple:
        return SETTINGS[setting]


def install():
    """The restorer's module works on SPZ's numbers from here on."""
    R.Decoded, R.fb = Rounded, Base()
    R.step_of = lambda setting: 2.0 ** (1 - setting[1])                 # (asked for, and not used: no row goes that way)
    R.axes_of = lambda m: axes_of(m) if m.any() else torch.zeros_like(m).float()
    for name, (one, more) in SETTINGS.items():
        file = Base.FCGS_ROOT / "checkpoints" / f"checkpoint_{name}.pkl"
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            beside = file.with_suffix(f".{os.getpid()}")
            beside.write_text(f"SPZ: {one} bits for the harmonics of degree 1, {more} for those of degrees 2 and 3\n")
            os.replace(beside, file)


def curve(cfg: dict) -> dict:
    """What the format itself gives: the test views of the scenes (`scene_set`, also `official@5/10`; `scene`: those whose names begin so) as its reader gives them back at every one of `rates`, and the uncompressed scene's."""
    from .fcgs_rate_quality import views_of
    from .fcgs_without_fm import plys_of
    from .scene_store import SceneStore

    out, settings, asked = Path(cfg["data.model_path"]), [float(v) for v in str(cfg["rates"]).split(",")], tuple(filter(None, str(cfg.get("scene") or "").split(",")))
    out.mkdir(parents=True, exist_ok=True)
    plys = sorted((p for p in plys_of(str(cfg["scene_set"])) if not asked or scene_id(p).startswith(asked)), key=lambda p: p.stat().st_size)
    store = SceneStore(out, cfg, plys, [R.fb.FCGS_ROOT / "checkpoints" / f"checkpoint_{v}.pkl" for v in settings])
    for ply in plys:
        if store.has(ply):
            continue
        main_memory.wait_for(1.0 + 1.0 * ply.stat().st_size / 248e6, f"SPZ's pictures of {scene_id(ply)[:12]}")
        numbers, views, rec = fb.read_gaussians_cpu(ply), views_of(ply), {}
        for v in settings:
            s = Rounded(SETTINGS[v], None, 0, *numbers, 0)
            rec |= R.judged(s, {str(v): lambda: s.dec.float(), **({} if rec else {"uncompressed": lambda: (s.own.float(), s.own_geo)})}, views, (str(v), "uncompressed"), bool(cfg.get("lpips", True)))          # noqa: B023
            del s
            torch.cuda.empty_cache()
        store.keep(ply, {"gaussians": len(numbers[0]), "views": len(views), "arms": rec})
        print(f"[spz] {scene_id(ply)[:12]}: {len(numbers[0])} Gaussians, PSNR " + ", ".join(f"{k} {r['psnr']:.3f}" for k, r in rec.items()), flush=True)
    return {"set": cfg["scene_set"], "rates": settings, "scenes": store.records_of(plys)}


def main(argv=None) -> int:
    install()
    argv = sys.argv[1:] if argv is None else argv
    cfg = load_config(argv[0], argv[1:])
    if str(cfg["mode"]) != "curve":
        return R.main(argv)
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    R.fb.fcgs()                                                         # (its rasteriser draws all pictures)
    out, got = Path(cfg["data.model_path"]), curve(cfg)
    (out / "results.json").write_text(json.dumps({"curve": got}, indent=1))
    (out / "per_view.json").write_text(json.dumps({"curve": {}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
