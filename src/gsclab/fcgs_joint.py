"""H-E (the external review's hypothesis 8; not registered yet, see docs/research_log/2026-12-15_e078_scaling_and_rendering.md):
FCGS's colour autoencoder (the fea path) learnt jointly with E069's shared extra component, by FCGS's own objective:
distortion of rendered training views plus lambda x bits / (Gaussians x 56) (arXiv 2410.08017, eq. 8). Everything
else stays as E069's checkpoint has it: the mask (so the same Gaussians take the fea path), the feq and geo symbols,
the quantisation steps, the hyperprior encoders and factorised models, the feq and geo probability models.

What changes with the transform, and so what the objective counts:
- the fea symbols (the latents) and their bits: FCGS's three components and the extra component, plus the
  hyperprior symbols' bits (Encoder_fea_hyp stays fixed, but its input moves);
- the decoded colours of the fea rows: the rendered views, and the feq stream's spatial context (its grids average
  every earlier Gaussian's decoded colours), so the feq bits too.

Exact gradients at a bounded memory, in four passes per step (one scene, some of its training views):
  A. no gradient: every fea row's latent (encoder + uniform noise, Q = 1, as FCGS trains) and decoded colours,
     chunk by chunk, the noise drawn per chunk from a seeded generator so that pass D draws the same;
  B. the rate of one part (chosen with probability proportional to its Gaussians), estimated from a random subset
     of its fea and feq rows, with the part's latents and fea colours as leaves: every gradient path of the rate
     (own symbols, channel context, hyperprior, extra component, and the grids of both spatial contexts) ends in
     those leaves or in the entropy model's parameters; back-propagated one stream and spatial group at a time, so
     that one group's grids are in memory (a set of grids is about 0.6 GB at FCGS's resolutions);
  C. the distortion of the views, rendered from all parts with the colours as a leaf;
  D. the transform's gradient: per chunk, the latents and colours recomputed with gradients and back-propagated
     with the leaves' gradients from B and C.
The test checks A-D against one autograd graph of the same loss on a small scene.

Not FCGS's: quantise() also clamps around the mean of the whole tensor (a no-op for these values), left out here
because the passes work in chunks.
"""
import torch
from torch import nn

from . import fcgs_bridge as fb
from . import fcgs_render as fr
from .fcgs_dict import row_bits

TRANSFORM = ("Encoder_fea", "Decoder_fea", "head_f_dc", "head_f_rst")
FEA_MODEL = ("latdim_2_griddim_fea", "context_analyzer_fea", "Decoder_fea_hyp", "fea_channel_ctx")
CHUNK = 65536                   # rows per pass of the transform (A and D draw their noise per chunk)
STREAM_WIDTH = 48               # the spatial grids' feature width (fea after its projection, feq)


# ---------------------------------------------------------------- what stays fixed in a part

def _groups(n: int) -> list[int]:
    return [0, n // 6, n // 6 * 2, n // 6 * 4, n]


@torch.no_grad()
def fixed_part(model, xyz: torch.Tensor, fea: torch.Tensor) -> dict:
    """compress()'s fixed steps for one part (as gsclab.fcgs_entropy.prepare): positions voxelised and sorted, the
    rows shuffled by torch.manual_seed(1), the mask, the feq colours, geometry, steps and hyperprior symbols; and
    the autoencoder's input rows."""
    fm = fb.fcgs()
    xyz, fea = fm.sorted_orig_voxels(xyz, fea)
    torch.manual_seed(1)
    order = torch.randperm(xyz.size(0))
    xyz, fea = xyz[order], fea[order]
    fe, op, sc, ro = torch.split(fea, [48, 1, 3, 4], dim=-1)
    _, norm_xyz, _ = fm.normalize_xyz(xyz, K=model.norm_radius)
    n = xyz.shape[0]
    rows = lambda f, x: torch.cat([f(x[i: i + CHUNK]) for i in range(0, x.shape[0], CHUNK)]) if len(x) else f(x)  # noqa: E731
    mask_fea = (rows(model.Encoder_mask, fea) > 0.01)[:, 0]
    mask_feq = ~mask_fea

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
    sn = _groups(n)
    return {"n": n, "xyz": xyz, "x56": fea[mask_fea], "mask_fea": mask_fea, "norm_xyz": norm_xyz,
            "freq": rows(model.freq_enc, norm_xyz), "sn": sn, "kn": [int(mask_fea[:s].sum()) for s in sn],
            "tn": [int(mask_feq[:s].sum()) for s in sn], "fe_q": fe_q, "q_fe": q_fe, "geo_q": geo_q,
            "fe_hyp_q": model.quantize(rows(model.Encoder_feq_hyp, fe_q), model.Q, True)}


def to(p: dict, device) -> dict:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in p.items()}


# ---------------------------------------------------------------- the transform

def noise(rows: int, width: int, seed: int, device) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.rand(rows, width, generator=g, device=device) - 0.5


def latents(model, x56: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return model.Encoder_fea(x56) + u * model.Q


def colours(model, lat: torch.Tensor) -> torch.Tensor:
    out = model.Decoder_fea(lat)
    return torch.cat([model.head_f_dc(out), model.head_f_rst(out)], -1)


def chunk_seed(seed: int, part: int, chunk: int) -> int:
    return seed * 1_000_003 + part * 10_007 + chunk


@torch.no_grad()
def forward_rows(model, p: dict, part: int, seed: int, keep: bool = True,
                 device="cuda") -> tuple[torch.Tensor | None, torch.Tensor]:
    """Pass A for one part: (latents, colours) of its fea rows on `device`, chunk by chunk (the part may sit on the
    CPU); the latents only with `keep` (the rate's part: a 1M part's latents take about 0.8 GB)."""
    lat, col = [], []
    for c, i in enumerate(range(0, p["x56"].shape[0], CHUNK)):
        x = p["x56"][i: i + CHUNK].to(device, non_blocking=True)
        z = latents(model, x, noise(x.shape[0], 256, chunk_seed(seed, part, c), x.device))
        if keep:
            lat.append(z)
        col.append(colours(model, z))
    if not col:
        empty = torch.zeros(0, 256, device=device)
        return (empty if keep else None), torch.zeros(0, 48, device=device)
    return (torch.cat(lat) if keep else None), torch.cat(col)


def backward_rows(model, p: dict, part: int, seed: int, g_col: torch.Tensor, g_lat: torch.Tensor | None = None):
    """Pass D for one part: the transform's gradient from the leaves' gradients (colours, and latents if given; on
    the gradients' device)."""
    for c, i in enumerate(range(0, p["x56"].shape[0], CHUNK)):
        x = p["x56"][i: i + CHUNK].to(g_col.device, non_blocking=True)
        z = latents(model, x, noise(x.shape[0], 256, chunk_seed(seed, part, c), x.device))
        s = (g_col[i: i + CHUNK] * colours(model, z)).sum()
        if g_lat is not None:
            s = s + (g_lat[i: i + CHUNK] * z).sum()
        s.backward()


# ---------------------------------------------------------------- the rate of one part

def _grids(model, xyz: torch.Tensor, values: torch.Tensor, determ: bool = False) -> tuple:
    from model.grid_utils import _grid_creater
    sp = model.feq_spatial_ctx
    return (_grid_creater.apply(xyz, values, sp.reso_3D, sp.off_3D, determ),
            _grid_creater.apply(xyz[:, 0:2], values, sp.reso_2D, sp.off_2D, determ),
            _grid_creater.apply(xyz[:, 0::2], values, sp.reso_2D, sp.off_2D, determ),
            _grid_creater.apply(xyz[:, 1:3], values, sp.reso_2D, sp.off_2D, determ))


def _read(model, grids: tuple, xyz: torch.Tensor) -> torch.Tensor:
    from model.grid_utils import _grid_encoder
    sp = model.feq_spatial_ctx
    g3, gxy, gxz, gyz = grids
    return torch.cat([_grid_encoder.apply(xyz, g3, sp.off_3D, sp.reso_3D),
                      _grid_encoder.apply(xyz[:, 0:2], gxy, sp.off_2D, sp.reso_2D),
                      _grid_encoder.apply(xyz[:, 0::2], gxz, sp.off_2D, sp.reso_2D),
                      _grid_encoder.apply(xyz[:, 1:3], gyz, sp.off_2D, sp.reso_2D)], -1)


def rate_pieces(model, extras: dict, p: dict, lat: torch.Tensor, col: torch.Tensor, rows_fea: torch.Tensor,
                rows_feq: torch.Tensor, z_seed: int):
    """Yield (stream, bits) of the sampled rows of one part, one spatial group at a time: fea (main symbols plus
    their hyperprior symbols) and feq (main symbols). Each piece builds its own group's grids from the leaves `lat`
    and `col` (the part's fea latents and decoded colours: the grids average every earlier row), so that a caller
    can back-propagate piece by piece with one group's grids in memory. The grids are compress()'s
    (gsclab.fcgs_entropy.Grids): fea averages the earlier fea rows' projected latents, feq every earlier Gaussian's
    decoded colours (the fea rows' colours move with the transform); group 0 reads zeros."""
    mask = p["mask_fea"]
    kn, sn, tn = p["kn"], p["sn"], p["tn"]
    xyz_fea, freq_fea = p["norm_xyz"][mask], p["freq"][mask]
    z_all = noise(len(rows_fea), 64, z_seed, lat.device) * model.Q
    group = torch.bucketize(rows_fea, torch.tensor(kn[1:4], device=rows_fea.device), right=True)
    for g in range(4):
        idx = (group == g).nonzero()[:, 0]
        if len(idx) == 0:
            continue
        rows = rows_fea[idx]
        if g == 0 or kn[g] == 0:
            ctx = lat.new_zeros(len(rows), 12 * STREAM_WIDTH)
        else:
            grids = _grids(model, xyz_fea[: kn[g]], model.latdim_2_griddim_fea(lat[: kn[g]]))
            ctx = _read(model, grids, xyz_fea[rows])
        x = lat[rows]
        z = model.Encoder_fea_hyp(x) + z_all[idx]
        r = {"ctx": torch.cat([ctx, freq_fea[rows]], -1), "hyper": z, "x": x, "q": torch.ones_like(x)}
        yield "fea", row_bits(model, "fea", r, extras.get("fea")).sum() + model.EF_fea(z, Q=model.Q).sum()
    xyz_feq, freq_feq = p["norm_xyz"][~mask], p["freq"][~mask]
    fea_at, feq_at = mask.nonzero()[:, 0], (~mask).nonzero()[:, 0]
    group = torch.bucketize(rows_feq, torch.tensor(tn[1:4], device=rows_feq.device), right=True)
    for g in range(4):
        idx = (group == g).nonzero()[:, 0]
        if len(idx) == 0:
            continue
        rows = rows_feq[idx]
        if g == 0 or sn[g] == 0:
            ctx = col.new_zeros(len(rows), 12 * STREAM_WIDTH)
        else:
            fe_final = col.new_zeros(p["n"], 48).index_put((fea_at,), col).index_put((feq_at,), p["fe_q"])
            grids = _grids(model, p["norm_xyz"][: sn[g]], fe_final[: sn[g]])
            ctx = _read(model, grids, xyz_feq[rows])
        r = {"ctx": torch.cat([ctx, freq_feq[rows]], -1), "hyper": p["fe_hyp_q"][rows], "x": p["fe_q"][rows],
             "q": p["q_fe"][rows]}
        yield "feq", row_bits(model, "feq", r, extras.get("feq")).sum()


def rate_scales(parts: list[dict], rate_part: int, rows_fea: torch.Tensor, rows_feq: torch.Tensor) -> dict:
    """Weights that turn the sampled rows' bits into an unbiased estimate of the scene's variable bits (the part is
    drawn with probability N_part / N, the rows uniformly without replacement)."""
    p = parts[rate_part]
    n_scene = sum(q["n"] for q in parts)
    n_fea, n_feq = p["x56"].shape[0], p["n"] - p["x56"].shape[0]
    return {"fea": n_scene / p["n"] * n_fea / max(len(rows_fea), 1),
            "feq": n_scene / p["n"] * n_feq / max(len(rows_feq), 1)}


# ---------------------------------------------------------------- distortion

def distortion(image: torch.Tensor, gt: torch.Tensor, weights: dict) -> torch.Tensor:
    """sum_k weights[k] x term k ("mse", "ssim" = 1 - SSIM, "l1"), the fidelity part of the objective."""
    return sum(w * _term(name, image, gt) for name, w in weights.items() if w)


def scene_tensors(parts: list[dict], cols: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(positions, colours, geometry [N, 8]) of every Gaussian of the scene on the colours' device, parts after one
    another; the fea rows take `cols`, the feq rows their quantised colours."""
    xyz, colour, geo = [], [], []
    for p, c in zip(parts, cols):
        d = c.device
        mask = p["mask_fea"].to(d)
        full = c.new_zeros(p["n"], 48)
        full[mask] = c
        full[~mask] = p["fe_q"].to(d)
        xyz.append(p["xyz"].to(d))
        colour.append(full)
        geo.append(p["geo_q"].to(d))
    return torch.cat(xyz), torch.cat(colour), torch.cat(geo)


# ---------------------------------------------------------------- one step

def step_loss_and_gradients(model, extras: dict, parts: list[dict], views: list, targets: list[torch.Tensor],
                            lam: float, weights: dict, rate_part: int, rows_fea: torch.Tensor,
                            rows_feq: torch.Tensor, seed: int) -> dict:
    """Passes A-D for one step; the gradients accumulate in the trainable parameters' .grad. The loss is
    mean over views of the distortion + lam x R / (N x 56), R the scene's variable bits (fea main + fea hyperprior
    + feq main) estimated from part `rate_part` (drawn with probability N_part / N) and its sampled rows."""
    n_scene = sum(p["n"] for p in parts)
    device = rows_fea.device
    # A
    lats, cols = zip(*(forward_rows(model, p, i, seed, keep=i == rate_part, device=device)
                       for i, p in enumerate(parts)))
    # B (the rate's part on the device; the other parts may stay on the CPU)
    lat_leaf = lats[rate_part].detach().clone().requires_grad_(True)
    col_leaf = cols[rate_part].detach().clone().requires_grad_(True)
    del lats
    scales = rate_scales(parts, rate_part, rows_fea, rows_feq)
    rate = 0.0
    for stream, bits in rate_pieces(model, extras, to(parts[rate_part], device), lat_leaf, col_leaf, rows_fea,
                                    rows_feq, z_seed=seed * 7 + 3):
        if bits.requires_grad:                  # not the feq rows of group 0: nothing trained reaches them
            (lam * scales[stream] * bits / (n_scene * 56)).backward()
        rate += scales[stream] * bits.item()
    # C
    xyz, colour, geo = scene_tensors(parts, cols)
    colour = colour.detach().requires_grad_(True)
    d = 0.0
    for v, gt in zip(views, targets):
        image = fr.render(xyz, geo, v, colours=colour)
        dv = distortion(image, gt, weights) / len(views)
        dv.backward()
        d += dv.item()
    del xyz, geo
    # D
    start = 0
    for i, q in enumerate(parts):
        g = colour.grad[start: start + q["n"]][q["mask_fea"].to(device)]
        if i == rate_part:
            g_col = g if col_leaf.grad is None else g + col_leaf.grad      # None: no sampled feq row past group 0
            backward_rows(model, q, i, seed, g_col, lat_leaf.grad)
        else:
            backward_rows(model, q, i, seed, g)
        start += q["n"]
    return {"distortion": d, "rate_bits": rate, "bits_per_gaussian": rate / n_scene,
            "loss": d + lam * rate / (n_scene * 56)}


def reference_loss(model, extras: dict, parts: list[dict], views: list, targets: list[torch.Tensor], lam: float,
                   weights: dict, rate_part: int, rows_fea: torch.Tensor, rows_feq: torch.Tensor,
                   seed: int) -> torch.Tensor:
    """The same loss as one autograd graph (small scenes only; the test's reference)."""
    n_scene = sum(p["n"] for p in parts)
    lats, cols = [], []
    for i, p in enumerate(parts):
        zs = []
        for c, j in enumerate(range(0, p["x56"].shape[0], CHUNK)):
            x = p["x56"][j: j + CHUNK]
            zs.append(latents(model, x, noise(x.shape[0], 256, chunk_seed(seed, i, c), x.device)))
        z = torch.cat(zs)
        lats.append(z)
        cols.append(colours(model, z))
    scales = rate_scales(parts, rate_part, rows_fea, rows_feq)
    rate = sum(scales[stream] * bits for stream, bits in rate_pieces(model, extras, parts[rate_part], lats[rate_part],
                                                                     cols[rate_part], rows_fea, rows_feq,
                                                                     z_seed=seed * 7 + 3))
    xyz, colour, geo = scene_tensors(parts, cols)
    d = sum(distortion(fr.render(xyz, geo, v, colours=colour), gt, weights) for v, gt in zip(views, targets))
    return d / len(views) + lam * rate / (n_scene * 56)


def trainable(model, extras: dict) -> list[nn.Parameter]:
    """Set requires_grad: the transform, the fea probability model and the fea extra component learn; all else is
    fixed. Returns the trainable parameters."""
    for prm in model.parameters():
        prm.requires_grad_(False)
    out = []
    for name in TRANSFORM + FEA_MODEL:
        for prm in getattr(model, name).parameters():
            prm.requires_grad_(True)
            out.append(prm)
    for s, e in extras.items():
        for prm in e.parameters():
            prm.requires_grad_(s == "fea" and prm.requires_grad)
        if s == "fea":
            out += [prm for prm in e.parameters() if prm.requires_grad]
    return out


def sample_rows(n: int, k: int, generator: torch.Generator, device) -> torch.Tensor:
    return torch.randperm(n, generator=generator)[: min(k, n)].to(device) if n else torch.zeros(0, dtype=torch.long,
                                                                                                device=device)


def part_choice(parts: list[dict], generator: torch.Generator) -> int:
    sizes = torch.tensor([p["n"] for p in parts], dtype=torch.float64)
    return int(torch.multinomial(sizes / sizes.sum(), 1, generator=generator))



# ---------------------------------------------------------------- the objective's terms separately (E079)

TERMS = ("mse", "ssim", "l1", "rate")


def _term(name: str, image: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    fb.fcgs()
    from utils.loss_utils import ssim
    if name == "mse":
        return ((image - gt) ** 2).mean()
    if name == "ssim":
        return 1 - ssim(image, gt)
    return (image - gt).abs().mean()


def term_gradients(model, extras: dict, parts: list[dict], views: list, targets: list[torch.Tensor], lam: float,
                   rate_part: int, rows_fea: torch.Tensor, rows_feq: torch.Tensor, seed: int,
                   params: list[nn.Parameter]) -> dict:
    """The gradients over `params` (flattened, on the CPU) of each term of the objective at the current weights:
    "mse", "ssim" (1 - SSIM), "l1" (each the mean over the views) and "rate" (lam R / (N x 56), estimated as in
    step_loss_and_gradients); passes A-D, with the views rendered again per term (one colour gradient in memory)
    and one pass D per term. Also the terms' values."""
    n_scene = sum(p["n"] for p in parts)
    device = rows_fea.device
    lats, cols = zip(*(forward_rows(model, p, i, seed, keep=i == rate_part, device=device)
                       for i, p in enumerate(parts)))
    lat_leaf = lats[rate_part].detach().clone().requires_grad_(True)
    col_leaf = cols[rate_part].detach().clone().requires_grad_(True)
    scales = rate_scales(parts, rate_part, rows_fea, rows_feq)
    for prm in params:
        prm.grad = None
    rate = 0.0
    # the rate's part on the device, as in step_loss_and_gradients (the parts may stay on the CPU: 2026-12-15, E079's
    # trial ran out of its 6 GB with a 2.0M-Gaussian scene's three parts all on the GPU)
    for stream, bits in rate_pieces(model, extras, to(parts[rate_part], device), lat_leaf, col_leaf, rows_fea,
                                    rows_feq, z_seed=seed * 7 + 3):
        if bits.requires_grad:
            (lam * scales[stream] * bits / (n_scene * 56)).backward()
        rate += scales[stream] * bits.item()
    del lats
    out, values = {}, {"rate": lam * rate / (n_scene * 56), "bits_per_gaussian": rate / n_scene}
    for prm in params:                      # the rate pieces touch no transform parameter: only the leaves
        assert prm.grad is None
    q = parts[rate_part]
    g_col = col_leaf.grad if col_leaf.grad is not None else torch.zeros_like(col_leaf)
    backward_rows(model, q, rate_part, seed, g_col, lat_leaf.grad)
    out["rate"] = torch.cat([prm.grad.flatten() for prm in params]).cpu()
    del lat_leaf, col_leaf
    xyz, colour, geo = scene_tensors(parts, cols)
    for name in TERMS[:3]:
        colour = colour.detach().requires_grad_(True)
        value = 0.0
        for v, gt in zip(views, targets):
            t = _term(name, fr.render(xyz, geo, v, colours=colour), gt) / len(views)
            t.backward()
            value += t.item()
        values[name] = value
        for prm in params:
            prm.grad = None
        start = 0
        for i, q in enumerate(parts):
            backward_rows(model, q, i, seed, colour.grad[start: start + q["n"]][q["mask_fea"].to(colour.device)])
            start += q["n"]
        out[name] = torch.cat([prm.grad.flatten() for prm in params]).cpu()
    for prm in params:
        prm.grad = None
    return {"gradients": out, "values": values}
