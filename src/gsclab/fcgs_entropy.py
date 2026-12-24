"""FCGS's probability model of the main symbols as a differentiable function (the dictionary theme's FCGS line,
docs/RESEARCH_PLAN.md §7, 2026-12-08), mirroring FCGS_model.compress() step for step but returning the ideal bits
(-log2 of the mixture's mass on each quantisation bin) in place of the arithmetic coder.

What stays fixed (the released network, so the coded symbols and the decoded scene are those of FCGS): the mask,
the attribute transform (Encoder_fea / Decoder_fea / heads), the quantisation steps, the hyperprior encoders and
their factorised models. `prepare` computes all of that once per part (<= 1M Gaussians, FCGS's encoder script).
What `main_bits` evaluates (and what an arm may train or extend), as compress() codes them:
  fea  latent of the autoencoded colours [N_fea, 256], step 1: spatial context, hyperprior, channel context
       (4 spatial groups x 4 channel groups of 64);
  feq  directly quantised colours [N_feq, 48], step Q_fe: the same three (4 spatial groups x 3 colour channels);
  geo  opacity, scale, rotation [N, 8], steps Q_op / Q_sc / Q_ro: spatial context and hyperprior (4 groups).
Spatial context of group g (g = 1..3; group 0 reads zeros): a grid built from the groups before it, read at the
group's own positions, plus the frequency encoding of its positions. fea builds it from the earlier fea Gaussians'
latents (through latdim_2_griddim_fea), feq from every earlier Gaussian's decoded colours, geo from every earlier
Gaussian's geometry symbols.
`extra` (optional) adds one mixture component per stream: extra[stream](context dict) -> (mean, scale, logit), each
shaped like the stream's symbols, reading only what the decoder has (the theme's dictionary block and its controls).
"""
import torch

from .fcgs_bridge import fcgs

STREAMS = ("fea", "feq", "geo")


def _groups(n: int) -> list[int]:
    return [0, n // 6, n // 6 * 2, n // 6 * 4, n]


@torch.no_grad()
def prepare(model, xyz: torch.Tensor, fea: torch.Tensor, determ: bool = True) -> dict:
    """The fixed part of compress() for one part of a scene: symbols, hyperprior symbols, positions, groups."""
    fm = fcgs()
    xyz, fea = fm.sorted_orig_voxels(xyz, fea)
    xyz_sorted = xyz                               # what compress() hands to G-PCC (devoxelised, Morton order)
    torch.manual_seed(1)
    order = torch.randperm(xyz.size(0))
    xyz, fea = xyz[order], fea[order]
    fe, op, sc, ro = torch.split(fea, [48, 1, 3, 4], dim=-1)
    _, norm_xyz, _ = fm.normalize_xyz(xyz, K=model.norm_radius)
    n = xyz.shape[0]
    mask_fea = (_rows_apply(model.Encoder_mask, fea) > 0.01)[:, 0]
    mask_feq = ~mask_fea

    lat_q = _quantize_rows(model, model.Encoder_fea, fea[mask_fea])

    def decode(z):
        out = model.Decoder_fea(z)
        return torch.cat([model.head_f_dc(out), model.head_f_rst(out)], -1)

    fe_dec = _rows_apply(decode, lat_q)

    def step(base, ad):
        return (base * ad[:, 0:1] + ad[:, 1:2]) * (1 + torch.tanh(ad[:, 2:3]))

    n_feq = int(mask_feq.sum())
    q_fe = step(model.Q_fe, model.ad_fe).repeat(n_feq, 48)
    q_op, q_sc, q_ro = (step(b, a).repeat(n, k) for b, a, k in ((model.Q_op, model.ad_op, 1),
                                                                (model.Q_sc, model.ad_sc, 3),
                                                                (model.Q_ro, model.ad_ro, 4)))
    fe_q = model.quantize(fe[mask_feq], q_fe, True)
    geo_q = torch.cat([model.quantize(op, q_op, True), model.quantize(sc, q_sc, True),
                       model.quantize(ro, q_ro, True)], -1)
    fe_final = torch.zeros(n, 48, device=xyz.device)
    fe_final[mask_fea] = fe_dec
    fe_final[mask_feq] = fe_q
    sn = _groups(n)
    return {
        "n": n, "norm_xyz": norm_xyz, "freq": _rows_apply(model.freq_enc, norm_xyz), "mask_fea": mask_fea,
        "mask_feq": mask_feq,
        "sn": sn, "kn": [int(mask_fea[:s].sum()) for s in sn], "tn": [int(mask_feq[:s].sum()) for s in sn],
        "lat_q": lat_q, "fe_q": fe_q, "geo_q": geo_q, "fe_final": fe_final, "q_fe": q_fe,
        "q_geo": torch.cat([q_op, q_sc, q_ro], -1),
        "lat_hyp_q": _quantize_rows(model, model.Encoder_fea_hyp, lat_q),
        "fe_hyp_q": _quantize_rows(model, model.Encoder_feq_hyp, fe_q),
        "geo_hyp_q": _quantize_rows(model, model.Encoder_geo_hyp, geo_q),
        "determ": determ, "xyz_sorted": xyz_sorted,
    }


CHUNK = 32768                    # rows read and evaluated at a time (memory does not grow with the part)
NET_CHUNK = 131072               # rows per pass of the fixed networks in `prepare`


def _rows_apply(fn, x: torch.Tensor) -> torch.Tensor:
    """fn over the rows of x in NET_CHUNK pieces (the same values as one pass; checked in the tests)."""
    if x.shape[0] <= NET_CHUNK:
        return fn(x)
    return torch.cat([fn(x[i: i + NET_CHUNK]) for i in range(0, x.shape[0], NET_CHUNK)])


def _quantize_rows(model, fn, x: torch.Tensor) -> torch.Tensor:
    """model.quantize(_rows_apply(fn, x), model.Q, True), the same values (checked in the tests), without its
    full-size temporaries. FCGS's quantize rounds (STE_multistep: round(x / Q) * Q, value by value) and then clamps
    to the mean of all the rounded values +- 15,000 Q (FCGS_model.clamp); here fn and the rounding run in NET_CHUNK
    pieces written into one buffer, and the clamp, with its bounds from the whole buffer, piece by piece. In one pass
    a part of 983,040 fea rows held three N x 256 float tensors (2.8 GiB) at once: E077's FDpT at lambda 16e-4
    (seed 0) ran out of its 3.5 GB there on 2026-12-24 (W&B 7apijj2w)."""
    if x.shape[0] <= NET_CHUNK:
        return model.quantize(fn(x), model.Q, True)
    Q = model.Q
    out = None
    for i in range(0, x.shape[0], NET_CHUNK):
        q = torch.round(fn(x[i: i + NET_CHUNK]) / Q) * Q
        if out is None:
            out = q.new_empty((x.shape[0],) + tuple(q.shape[1:]))
        out[i: i + q.shape[0]] = q
        del q
    x_mean = out.mean()
    x_min, x_max = x_mean - 15_000 * Q, x_mean + 15_000 * Q
    for i in range(0, x.shape[0], NET_CHUNK):
        out[i: i + NET_CHUNK] = torch.clamp(out[i: i + NET_CHUNK], min=x_min, max=x_max)
    return out


class Grids:
    """compress()'s spatial context for one stream's coded rows in one part, as FCGS's Spatial_CTX computes it,
    but with each group's grids built once and the rows read in chunks, so any subset of rows can be asked for:
    group g's grids come from the rows decoded before it (fea: the earlier fea rows' latents through the grid
    projection; feq: every earlier Gaussian's decoded colours; geo: every earlier Gaussian's geometry symbols)."""

    def __init__(self, model, p: dict, stream: str):
        self.model, self.p, self.stream = model, p, stream
        self.sel = {"fea": p["mask_fea"], "feq": p["mask_feq"], "geo": None}[stream]
        self.cum = {"fea": p["kn"], "feq": p["tn"], "geo": p["sn"]}[stream]
        self.xyz = p["norm_xyz"] if self.sel is None else p["norm_xyz"][self.sel]
        self.freq = p["freq"] if self.sel is None else p["freq"][self.sel]
        self.width = 8 if stream == "geo" else 48
        self.n = self.xyz.shape[0]

    def build(self, g: int) -> tuple:
        from model.grid_utils import _grid_creater
        p, sp, sn = self.p, self.model.feq_spatial_ctx, self.p["sn"]
        if self.stream == "fea":
            xyz = self.xyz[: self.cum[g]]
            values = torch.cat([self.model.latdim_2_griddim_fea(p["lat_q"][i: i + CHUNK])
                                for i in range(0, self.cum[g], CHUNK)]) if self.cum[g] else p["lat_q"].new_zeros(0, 48)
        else:
            xyz = p["norm_xyz"][: sn[g]]
            values = (p["fe_final"] if self.stream == "feq" else p["geo_q"])[: sn[g]]
        d = p["determ"]
        return (_grid_creater.apply(xyz, values, sp.reso_3D, sp.off_3D, d),
                _grid_creater.apply(xyz[:, 0:2], values, sp.reso_2D, sp.off_2D, d),
                _grid_creater.apply(xyz[:, 0::2], values, sp.reso_2D, sp.off_2D, d),
                _grid_creater.apply(xyz[:, 1:3], values, sp.reso_2D, sp.off_2D, d))

    def read(self, grids: tuple, xyz: torch.Tensor) -> torch.Tensor:
        from model.grid_utils import _grid_encoder
        sp = self.model.feq_spatial_ctx
        g3, gxy, gxz, gyz = grids
        return torch.cat([_grid_encoder.apply(xyz, g3, sp.off_3D, sp.reso_3D),
                          _grid_encoder.apply(xyz[:, 0:2], gxy, sp.off_2D, sp.reso_2D),
                          _grid_encoder.apply(xyz[:, 0::2], gxz, sp.off_2D, sp.reso_2D),
                          _grid_encoder.apply(xyz[:, 1:3], gyz, sp.off_2D, sp.reso_2D)], -1)

    def group_of(self, rows: torch.Tensor) -> torch.Tensor:
        return torch.bucketize(rows, torch.tensor(self.cum[1:4], device=rows.device), right=True)

    def context(self, rows: torch.Tensor | None = None) -> torch.Tensor:
        """[len(rows), 12 x width + 27] for coded rows `rows` (all rows if None); group 0 reads zeros."""
        rows = torch.arange(self.n, device=self.xyz.device) if rows is None else rows
        out = self.xyz.new_zeros(len(rows), 12 * self.width)
        group = self.group_of(rows)
        for g in (1, 2, 3):
            idx = (group == g).nonzero()[:, 0]
            if len(idx) == 0:
                continue
            grids = self.build(g)
            for i in range(0, len(idx), CHUNK):
                part = idx[i: i + CHUNK]
                out[part] = self.read(grids, self.xyz[rows[part]])
            del grids
        return torch.cat([out, self.freq[rows]], -1)


def spatial_context(model, p: dict, stream: str) -> torch.Tensor:
    """compress()'s spatial-context input for every coded row of `stream`, groups in order."""
    fcgs()
    return Grids(model, p, stream).context()


def mixture_bits(x, means, scales, logits, q) -> torch.Tensor:
    """-log2 of the mixture's mass on the bin [x - q/2, x + q/2] (FCGS's likelihood; mass bounded below at 1e-9)."""
    probs = torch.softmax(torch.stack(logits, -1), -1)
    mass = 0
    for k, (m, s) in enumerate(zip(means, scales)):
        normal = torch.distributions.normal.Normal(m, torch.clamp(s, min=1e-9))
        mass = mass + probs[..., k] * torch.abs(normal.cdf(x + 0.5 * q) - normal.cdf(x - 0.5 * q))
    return -torch.log2(torch.clamp(mass, min=1e-9))


def main_bits(model, p: dict, extra: dict | None = None) -> dict:
    """Ideal bits of each stream's main symbols, coded as compress() codes them (plus `extra` components)."""
    out = {}
    # fea: [N_fea, 256]
    ctx = spatial_context(model, p, "fea")
    kn, x = p["kn"], p["lat_q"]
    sp = [torch.split(model.context_analyzer_fea(ctx[kn[g]: kn[g + 1]]), [256, 256, 256], -1) for g in range(4)]
    hp = torch.split(model.Decoder_fea_hyp(p["lat_hyp_q"]), [256, 256, 256], -1)
    ch = model.fea_channel_ctx.forward(x)
    comps = [torch.cat([s[i] for s in sp], 0) for i in range(3)], hp, ch
    out["fea"] = _stream_bits(x, comps, torch.ones_like(x), extra, "fea", {"ctx": ctx, "hyper": p["lat_hyp_q"], "x": x})
    # feq: [N_feq, 48]
    ctx = spatial_context(model, p, "feq")
    tn, x = p["tn"], p["fe_q"]
    sp = [torch.split(model.context_analyzer_feq(ctx[tn[g]: tn[g + 1]]), [48, 48, 48], -1) for g in range(4)]
    hp = torch.split(model.Decoder_feq_hyp(p["fe_hyp_q"]), [48, 48, 48], -1)
    ch = model.feq_channel_ctx.forward(x)
    comps = [torch.cat([s[i] for s in sp], 0) for i in range(3)], hp, ch
    out["feq"] = _stream_bits(x, comps, p["q_fe"], extra, "feq", {"ctx": ctx, "hyper": p["fe_hyp_q"], "x": x})
    # geo: [N, 8], two components
    ctx = spatial_context(model, p, "geo")
    sn, x = p["sn"], p["geo_q"]
    sp = [torch.split(model.context_analyzer_geo(ctx[sn[g]: sn[g + 1]]), [8, 8, 8], -1) for g in range(4)]
    hp = torch.split(model.Decoder_geo_hyp(p["geo_hyp_q"]), [8, 8, 8], -1)
    comps = [torch.cat([s[i] for s in sp], 0) for i in range(3)], hp
    out["geo"] = _stream_bits(x, comps, p["q_geo"], extra, "geo", {"ctx": ctx, "hyper": p["geo_hyp_q"], "x": x})
    return out


def _stream_bits(x, comps, q, extra, stream, context) -> torch.Tensor:
    """Sum of the mixture bits of one stream; the channel context's causality is inside its module (each channel
    group reads only the groups before it), as compress() uses it."""
    means, scales, logits = ([c[i] for c in comps] for i in range(3))
    if extra is not None and stream in extra:
        m, s, l = extra[stream](context)
        means, scales, logits = means + [m], scales + [s], logits + [l]
    return mixture_bits(x, means, scales, logits, q).sum()
