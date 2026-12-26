"""A part of a scene prepared and read with less of the card's memory, the values unchanged. FCGS's latents (fea's [rows, 256] symbols, 1 GB
for a part whose 1,000,000 Gaussians are all fea's, and their hyperprior's [rows, 64]) are made piece by piece and stay on the CPU; the card
gets the rows a pass asks for.

    prepared     what fcgs_entropy.prepare returns, the streams' tensors on the CPU already (parked moves the rest);
    parked       fcgs_memory_train.parked with the frequencies (108 MB a part) on the CPU too: a scene keeps the parts it has seen;
    stream_view  a parked part for one stream: on the card whole only the frequencies and what the grids are built from (feq: every row's
                 colours, geo: its symbols), the stream's other tensors as OnCall and its steps as the one row they are;
    OnCall       a tensor on the CPU whose rows arrive on the card: rows are all fcgs_dict._rows, fcgs_entropy.Grids and the candidates'
                 features ask of a stream's symbols;
    Some         some columns of such a tensor (or of any), the same way: a memory without a head of its own reads the channels that move only;
    LeanGrids    fcgs_entropy.Grids whose grids are made where they stay: FCGS's own code holds four copies of a grid for a moment (292 MiB each
                 for the 3D grid of fea and of feq), more than any other step of a whole scene's measurement needed.
"""
from __future__ import annotations

import torch

from . import fcgs_memory_train as T
from .fcgs_bridge import fcgs
from .fcgs_entropy import CHUNK, NET_CHUNK, Grids, _groups, _rows_apply, prepare

CLAMP = 15_000                                                          # FCGS_model.clamp: the mean +- this many steps


class OnCall:
    """The rows of `kept` (on the CPU) on `onto`; indexed by a slice or by rows on any device."""

    device = torch.device("cpu")                                        # where its rows are looked up (fcgs_scene_memory.scene_features)

    def __init__(self, kept: torch.Tensor, onto="cuda"):
        assert kept.device.type == "cpu", kept.device
        self.kept, self.onto, self.shape, self.dtype, self.some = kept, onto, kept.shape, kept.dtype, {}

    def __len__(self) -> int:
        return len(self.kept)

    def __getitem__(self, rows) -> torch.Tensor:
        return self.kept[rows if isinstance(rows, slice) else rows.cpu()].to(self.onto)

    def new_zeros(self, *size) -> torch.Tensor:
        return torch.zeros(*size, dtype=self.dtype, device=self.onto)

    def columns(self, which: torch.Tensor) -> torch.Tensor:
        """These columns of every row, on `onto` (made once)."""
        key = tuple(which.tolist())
        if key not in self.some:
            self.some[key] = self.kept[:, which.cpu()].to(self.onto)
        return self.some[key]


class Some:
    """The columns `which` of a [rows, columns] tensor (or an OnCall): `Some(x, which)[rows]` is x[rows][..., which]."""

    def __init__(self, x, which: torch.Tensor):
        self.whole = isinstance(x, OnCall)                              # (its columns are on the card, nothing else left to choose)
        self.x = x.columns(which) if self.whole else x
        self.device, self.which = self.x.device, which.to(self.x.device)

    def __getitem__(self, rows: torch.Tensor) -> torch.Tensor:
        return self.x[rows] if self.whole else self.x[rows[..., None], self.which]


WHOLE = {"fe_final", "geo_q"}                                           # what fcgs_entropy.Grids.build reads row by row for feq and geo
STEPS = {"q_fe", "q_geo"}


def parked(p: dict) -> dict:
    """A part of `prepared` with nothing on the card but its positions and the two masks."""
    return {**T.parked(p), "freq": p["freq"].cpu()}


def one_row(steps: torch.Tensor, device) -> torch.Tensor:
    """[rows, channels] steps that are the same in every row, as one row on `device` that every row reads."""
    assert bool((steps == steps[:1]).all()), "the rows' steps differ"
    return steps[:1].to(device).expand(len(steps), -1)


def stream_view(p: dict, stream: str, device="cuda") -> dict:
    """The parked part with the stream's own tensors within reach of `device`, the values unchanged (the module's text)."""
    def view(k: str):
        return p[k].to(device) if k in WHOLE else one_row(p[k], device) if k in STEPS else OnCall(p[k].cpu(), device)

    return {**p, "freq": p["freq"].to(device), **{k: view(k) for k in T.STREAM_KEYS[stream]}}


def grid(xyz: torch.Tensor, values: torch.Tensor, resolutions: torch.Tensor, offsets: torch.Tensor, cells: int = 1 << 18) -> torch.Tensor:
    """What FCGS's _grid_creater (model/grid_utils.py, `determ`) makes, to the bit: its kernel's whole numbers become the means where they
    lie, `cells` cells at a time."""
    import _gridcreater
    xyz, values = xyz.contiguous(), values.contiguous()
    assert values.dtype == torch.float32, values.dtype
    sums = torch.zeros(int(offsets[-1]), values.shape[1], dtype=torch.int32, device=values.device)
    weights = sums.new_zeros(len(sums), 1)
    _gridcreater.grid_creater_forward_determ(xyz, values, sums, weights, offsets, resolutions, *xyz.shape, values.shape[1], len(offsets) - 1)
    means, weights = sums.view(torch.float32), weights.to(torch.float32) * 1e-4 + 1e-9
    for i in range(0, len(sums), cells):
        means[i: i + cells] = sums[i: i + cells].to(torch.float32) * 1e-4 / weights[i: i + cells]
    return means


class LeanGrids(Grids):
    """The same grids with less of the card's memory on the way (the module's text)."""

    @torch.no_grad()
    def build(self, g: int) -> tuple:
        p, sp, n = self.p, self.model.feq_spatial_ctx, self.p["sn"][g]
        assert p["determ"]
        if self.stream == "fea":
            n = self.cum[g]
            xyz, values = self.xyz[:n], self.xyz.new_empty(n, self.width)
            for i in range(0, n, CHUNK):
                values[i: i + CHUNK] = self.model.latdim_2_griddim_fea(p["lat_q"][i: i + CHUNK])[: n - i]
        else:
            xyz, values = p["norm_xyz"][:n], (p["fe_final"] if self.stream == "feq" else p["geo_q"])[:n]
        return (grid(xyz, values, sp.reso_3D, sp.off_3D),
                *(grid(xyz[:, at], values, sp.reso_2D, sp.off_2D) for at in (slice(0, 2), slice(0, None, 2), slice(1, 3))))


class Clamped(Exception):
    """FCGS's clamp may be at work: the original has to do it."""


def _rounded(fn, x: torch.Tensor, step, device="cuda") -> torch.Tensor:
    """FCGS_model.quantize(fn(x), step, True) of rows on the CPU, computed on `device` piece by piece and kept on the CPU:
    round(v / step) * step, then the clamp to the mean +- CLAMP steps, which changes nothing when the values' whole range is narrower than
    CLAMP steps (step: a number, or a tensor that broadcasts over the rows)."""
    n, out, low, high = len(x), None, float("inf"), float("-inf")
    for i in range(0, max(n, 1), NET_CHUNK):
        z = torch.round(fn(x[i: i + NET_CHUNK].to(device)) / step) * step
        if out is None:
            out = torch.empty(n, z.shape[1], dtype=z.dtype)
        if n:
            a, b = z.aminmax()
            low, high = min(low, a.item()), max(high, b.item())
            out[i: i + len(z)] = z.cpu()
        del z
    if n and not high - low < 0.99 * CLAMP * float(torch.as_tensor(step).min()):
        raise Clamped(f"values from {low} to {high}")
    return out


@torch.no_grad()
def prepared(model, xyz: torch.Tensor, fea: torch.Tensor, device="cuda") -> dict:
    """prepare(model, xyz.to(device), fea.to(device)) of a part given on the CPU; the positions, frequencies, masks and `xyz_sorted` on
    `device`, the rest on the CPU."""
    try:
        return _prepared(model, xyz, fea, device)
    except Clamped:
        p = prepare(model, xyz.to(device), fea.to(device))
        return {**T.parked(p), "xyz_sorted": p["xyz_sorted"]}


def _prepared(model, xyz: torch.Tensor, fea: torch.Tensor, device) -> dict:
    fm = fcgs()
    xyz, fea = fm.sorted_orig_voxels(xyz.to(device), fea.to(device))
    xyz_sorted = xyz
    torch.manual_seed(1)
    order = torch.randperm(xyz.size(0))
    xyz, fea = xyz[order], fea[order]
    _, norm_xyz, _ = fm.normalize_xyz(xyz, K=model.norm_radius)
    n = xyz.shape[0]
    mask_fea = (_rows_apply(model.Encoder_mask, fea) > 0.01)[:, 0]
    mask_feq = ~mask_fea
    fea = fea.cpu()
    at_fea, at_feq = mask_fea.cpu(), mask_feq.cpu()

    def step(base, ad):
        return (base * ad[:, 0:1] + ad[:, 1:2]) * (1 + torch.tanh(ad[:, 2:3]))

    def decode(z):
        out = model.Decoder_fea(z)
        return torch.cat([model.head_f_dc(out), model.head_f_rst(out)], -1)

    def same(x):
        return x

    q_fe = step(model.Q_fe, model.ad_fe)                                # one step for the 48 colour channels, [1, 1]
    q_geo = torch.cat([step(b, a).repeat(1, k) for b, a, k in ((model.Q_op, model.ad_op, 1), (model.Q_sc, model.ad_sc, 3), (model.Q_ro, model.ad_ro, 4))], -1)
    out = {"n": n, "norm_xyz": norm_xyz, "mask_fea": mask_fea, "mask_feq": mask_feq, "determ": True, "xyz_sorted": xyz_sorted}
    out["lat_q"] = _rounded(model.Encoder_fea, fea[at_fea], model.Q, device)
    out["lat_hyp_q"] = _rounded(model.Encoder_fea_hyp, out["lat_q"], model.Q, device)
    out["fe_q"] = _rounded(same, fea[at_feq, :48], q_fe, device)
    out["fe_hyp_q"] = _rounded(model.Encoder_feq_hyp, out["fe_q"], model.Q, device)
    out["geo_q"] = torch.cat([_rounded(same, fea[:, 48 + a: 48 + b], q_geo[:, a: b], device) for a, b in ((0, 1), (1, 4), (4, 8))], -1)       # (a clamp each)
    out["geo_hyp_q"] = _rounded(model.Encoder_geo_hyp, out["geo_q"], model.Q, device)
    out["q_fe"], out["q_geo"] = q_fe.cpu().repeat(len(out["fe_q"]), 48), q_geo.cpu().repeat(n, 1)
    fe_final = torch.zeros(n, 48)
    if len(out["lat_q"]):
        fe_final[at_fea] = torch.cat([decode(z.to(device)).cpu() for z in out["lat_q"].split(NET_CHUNK)])
    fe_final[at_feq] = out["fe_q"]
    sn = _groups(n)
    return {**out, "fe_final": fe_final, "freq": _rows_apply(model.freq_enc, norm_xyz), "sn": sn,
            "kn": [int(mask_fea[:s].sum()) for s in sn], "tn": [int(mask_feq[:s].sum()) for s in sn]}
