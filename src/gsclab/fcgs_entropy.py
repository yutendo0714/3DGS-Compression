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
    torch.manual_seed(1)
    order = torch.randperm(xyz.size(0))
    xyz, fea = xyz[order], fea[order]
    fe, op, sc, ro = torch.split(fea, [48, 1, 3, 4], dim=-1)
    _, norm_xyz, _ = fm.normalize_xyz(xyz, K=model.norm_radius)
    n = xyz.shape[0]
    mask_fea = (model.Encoder_mask(fea) > 0.01)[:, 0]
    mask_feq = ~mask_fea

    lat_q = model.quantize(model.Encoder_fea(fea[mask_fea]), model.Q, True)
    out = model.Decoder_fea(lat_q)
    fe_dec = torch.cat([model.head_f_dc(out), model.head_f_rst(out)], -1)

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
        "n": n, "norm_xyz": norm_xyz, "freq": model.freq_enc(norm_xyz), "mask_fea": mask_fea, "mask_feq": mask_feq,
        "sn": sn, "kn": [int(mask_fea[:s].sum()) for s in sn], "tn": [int(mask_feq[:s].sum()) for s in sn],
        "lat_q": lat_q, "fe_q": fe_q, "geo_q": geo_q, "fe_final": fe_final, "q_fe": q_fe,
        "q_geo": torch.cat([q_op, q_sc, q_ro], -1),
        "lat_hyp_q": model.quantize(model.Encoder_fea_hyp(lat_q), model.Q, True),
        "fe_hyp_q": model.quantize(model.Encoder_feq_hyp(fe_q), model.Q, True),
        "geo_hyp_q": model.quantize(model.Encoder_geo_hyp(geo_q), model.Q, True),
        "determ": determ,
    }


def spatial_context(model, p: dict, stream: str) -> torch.Tensor:
    """compress()'s spatial-context input for every coded row of `stream`, groups in order."""
    sn, xyz, sp = p["sn"], p["norm_xyz"], model.feq_spatial_ctx
    if stream == "fea":
        sel, values, cum = p["mask_fea"], model.latdim_2_griddim_fea(p["lat_q"]), p["kn"]
        ctx = [sp.forward(xyz[: sn[g]][sel[: sn[g]]], xyz[sn[g]: sn[g + 1]][sel[sn[g]: sn[g + 1]]],
                          values[: cum[g]], determ=p["determ"]) for g in (1, 2, 3)]
    else:
        sel = p["mask_feq"] if stream == "feq" else None
        values = p["fe_final"] if stream == "feq" else p["geo_q"]
        ctx = [sp.forward(xyz[: sn[g]], xyz[sn[g]: sn[g + 1]] if sel is None else xyz[sn[g]: sn[g + 1]][sel[sn[g]: sn[g + 1]]],
                          values[: sn[g]], determ=p["determ"]) for g in (1, 2, 3)]
    first = (sn[1] if sel is None else int(sel[: sn[1]].sum()))
    ctx = torch.cat([ctx[0].new_zeros(first, ctx[0].shape[-1]), *ctx], 0)
    freq = p["freq"] if sel is None else p["freq"][sel]
    return torch.cat([ctx, freq], -1)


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
