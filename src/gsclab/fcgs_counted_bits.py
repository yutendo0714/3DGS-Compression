"""The held-out evaluation's bits of an FCGS mixture (FCGS's own components and at most one extra component a stream), ideal and
coded: the numbers of gsclab.fcgs_dict.stream_bits and gsclab.fcgs_geo.geo_bits with `coded`, to the bit, without their waits.

Those two run the networks twice per piece of rows (once for the ideal bits, once for the coder), write FCGS's files with the CDF
at every level of each file (at lambda 1e-4 a file of fea spans up to about 950 levels), and wait for the GPU after every
component; torch.distributions checks its arguments, and channels chosen by Python lists are copied to the GPU, and each check and
copy waits as well. On the card this project shares, E069's FM on E074's 100 held-out scenes took 8.4 h at lambda 4e-4 that way
(W&B lduxujna). Here the mixture of a piece is computed once, the ideal bits are summed on the GPU in the same order, and the
coder's bits are counted by gsclab.fcgs_coded_sizes (FCGS's own coder, given the two numbers it reads of each symbol), many files
at once; the next scene is read, and its geometry features are computed, while the present one is measured.

`evaluate` returns the records of gsclab.fcgs_train.evaluate (every stream) or gsclab.fcgs_geo_train.evaluate (geo alone) with
coded=True. scripts/analysis/hand_probes/E074/e074_counted_bits_check.py compares both ways on whole parts.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from . import fcgs_bridge as fb
from .fcgs_coded_sizes import Sizes, intervals, spans
from .fcgs_dict import ROW_CHUNK, _rows, fcgs_components
from .fcgs_entropy import Grids, mixture_bits, prepare
from .fcgs_geo import CODER_CHUNK


@contextlib.contextmanager
def unchecked():
    """torch.distributions without its checks of arguments (each waits for the GPU); its values are the same."""
    before = torch.distributions.Distribution._validate_args
    torch.distributions.Distribution.set_default_validate_args(False)
    try:
        yield
    finally:
        torch.distributions.Distribution.set_default_validate_args(before)


def places(extra, device) -> tuple:
    """(per channel group j, which channels the groups before it hold [channels]; each channel's place when the groups' channels
    follow one another) of an extra component (fcgs_dict.Extra or fcgs_geo.GeoExtra)."""
    joined = [c for group in extra.groups for c in group]
    before = torch.zeros(len(extra.groups), len(joined), dtype=torch.bool)
    for j, group in enumerate(extra.groups):
        before[j + 1:, group] = True
    return before.to(device), torch.argsort(torch.tensor(joined)).to(device)


def outputs(extra, r: dict, where: tuple) -> tuple:
    """`extra`'s forward: the same networks on the same queries, one channel group after another. The groups' channels are chosen by
    tensors on the GPU: a Python list is copied there at every use, and each copy waits."""
    before, order = where
    x, several, out = r["x"], len(extra.groups) > 1, []
    for j, group in enumerate(extra.groups):
        parts = [r["ctx"], r["hyper"]] + ([torch.where(before[j], x, 0.0)] if several else [])
        onehot = x.new_zeros(x.shape[0], len(extra.groups))
        onehot[:, j] = 1
        q = torch.cat(parts + [onehot] + ([r["g"]] if getattr(extra, "use_geometry", False) else []), -1)
        y = torch.cat([extra.skip(q), extra.post(extra.read(extra.pre(extra.inp(q))))], -1)
        mean, scale, logit = (extra.heads_out[name](y)[:, :len(group)] for name in ("mean", "scale", "logit"))
        out.append((mean, torch.nn.functional.softplus(scale) + 1e-6, logit))
    return tuple(torch.cat([o[k] for o in out], 1)[:, order] for k in range(3))


@torch.no_grad()
def stream_bits(model, p: dict, stream: str, extra=None, g: torch.Tensor | None = None) -> dict:
    """{"ideal", "rows", "coded"} of a stream's coded rows in the prepared part p, under FCGS's components and `extra`; g: the
    geometry features of geo's rows, for an extra component that reads them."""
    grids = Grids(model, p, stream)
    total = torch.zeros((), dtype=torch.float64, device=grids.xyz.device)
    sizes = Sizes(CODER_CHUNK)
    where = places(extra, grids.xyz.device) if extra is not None else None
    g = g.to(grids.xyz.device) if g is not None else None
    with unchecked():
        for stage in range(4):
            lo, hi = grids.cum[stage], grids.cum[stage + 1]
            if hi <= lo:
                continue
            built = grids.build(stage) if stage > 0 else None
            for i in range(lo, hi, ROW_CHUNK):
                rows = torch.arange(i, min(i + ROW_CHUNK, hi), device=grids.xyz.device)
                ctx = grids.read(built, grids.xyz[rows]) if built is not None else grids.xyz.new_zeros(len(rows), 12 * grids.width)
                ctx = torch.cat([ctx, grids.freq[rows]], -1)
                r = _rows(p, stream, grids, rows, ctx)
                if g is not None:
                    r["g"] = g[rows]
                comps = fcgs_components(model, stream, r)
                if extra is not None:
                    comps.append(outputs(extra, r, where))
                means, scales, logits = ([c[k] for c in comps] for k in range(3))
                total += mixture_bits(r["x"], means, scales, logits, r["q"]).sum(-1).double().sum()
                probs = torch.softmax(torch.stack(logits, -1), -1)
                x, q = r["x"].contiguous().view(-1), r["q"].contiguous().view(-1)
                sizes.add("", *intervals(*spans(x, q, CODER_CHUNK), q, torch.stack(means, -1).view(-1, len(comps)),
                                         torch.stack(scales, -1).view(-1, len(comps)), probs.view(-1, len(comps))))
            del built
    return {"ideal": total.item(), "rows": grids.n, "coded": sizes.flush().get("", 0)}


AHEAD_BYTES = 1.5e9                    # main memory: a scene's arrays are as large as its file, and the largest scenes have 2 GB


def ahead(items: list, load, size=lambda item: 0, most: float = 0):
    """(item, load(item)) in order; a thread loads the next item while the caller works on the present one, if the two together are of at
    most `most` in `size`."""
    with ThreadPoolExecutor(1) as pool:
        coming = None
        for k, item in enumerate(items):
            now = load(item) if coming is None else coming.result()
            coming = pool.submit(load, items[k + 1]) if k + 1 < len(items) and size(item) + size(items[k + 1]) <= most else None
            yield item, now
            del now


def geometry_of(xyz: torch.Tensor, threads: int, file: Path | None) -> torch.Tensor:
    """gsclab.fcgs_geo_train.part_geometry of a part's positions, kept in `file` with a digest of the positions and of the code that made
    it (18 of E074's 24 evaluations ask for the same parts' features, some 18 s of 4 threads for a million Gaussians)."""
    from . import fcgs_geo
    from .fcgs_geo_train import part_geometry

    if file is None:
        return part_geometry(xyz, threads)
    key = hashlib.sha256(Path(fcgs_geo.__file__).read_bytes() + xyz.contiguous().numpy().tobytes()).hexdigest()
    if file.exists():
        kept = torch.load(io.BytesIO(file.read_bytes()), weights_only=True)
        if kept["key"] == key:
            return kept["g"]
    g = part_geometry(xyz, threads)
    file.parent.mkdir(parents=True, exist_ok=True)
    made = file.with_name(f"{file.name}.{os.getpid()}")
    data = io.BytesIO()
    torch.save({"key": key, "g": g}, data)
    made.write_bytes(data.getvalue())
    os.replace(made, file)
    return g


def evaluate(model, extras: dict, scenes: list[Path], streams: tuple, use_geometry: bool = False, threads: int = 4, store=None,
             keep: Path | None = None) -> dict:
    """{scene: {stream: {"ideal", "rows", "coded"}, "gaussians"}} of every part of the scenes. With `store` (gsclab.scene_store): the
    scenes it holds are not measured again, the others are kept in it. `keep`: a folder for the parts' geometry features."""
    from .fcgs_geo_train import part_rows
    from .fcgs_train import parts_of, scene_id

    def load(ply: Path) -> tuple:
        xyz, fea, count = parts_of(ply, device="cpu")
        file = [None if keep is None else Path(keep) / f"{scene_id(ply)}_{k}.pt" for k in range(count)]
        return xyz, fea, [geometry_of(xyz[part_rows(xyz, k)], threads, file[k]) if use_geometry else None for k in range(count)]

    out = {}
    left = [ply for ply in scenes if store is None or not store.has(ply)]
    for ply, (xyz, fea, geometries) in ahead(left, load, lambda ply: ply.stat().st_size, AHEAD_BYTES):
        parts = []
        for k, g in enumerate(geometries):
            rows = part_rows(xyz, k)
            p = prepare(model, xyz[rows].cuda(), fea[rows].cuda())
            parts.append({s: stream_bits(model, p, s, extras.get(s), g if s == "geo" else None) for s in streams} | {"gaussians": p["n"]})
            del p
            torch.cuda.empty_cache()
        record = {s: {key: sum(part[s][key] for part in parts) for key in parts[0][s]} for s in streams}
        record["gaussians"] = sum(part["gaussians"] for part in parts)
        out[scene_id(ply)] = record
        if store is not None:
            store.keep(ply, record)
        del xyz, fea, geometries
    return out if store is None else store.records_of(scenes)
