"""E074 (docs/experiments/E074_fcgs_geo_context.md): FCGS's geo stream (opacity, scale, rotation: 8 channels, which
FCGS codes with its spatial context and hyperprior only, no channel context) with more of what the decoder has, read
by E069's extra mixture component (gsclab.fcgs_dict.Extra, copied here with two options; E069's modules stay as
they are while E069 runs):
  channel groups  "cc3": opacity | scale | rotation; "cc8": one channel at a time. A group reads its row's decoded
                  earlier groups (zeros after) and its one-hot, as E069's block reads fea's and feq's channel groups;
                  "none" is E069's geo (one group, no prefix).
  geometry        24 features of the decoded positions (`geometry`) appended to the query.
With groups "none" and no geometry the block is E069's (same layers, same initialisation for a seed; tested).

Positions as the decoder has them. FCGS codes a part's positions with G-PCC, losslessly, on a 16-bit grid of the
part's bounding box (gpcc_utils.voxelize: round((x - min) / (max - min) * 65535) per axis), sorts them by their
Morton code, devoxelises them, and `fcgs_entropy.prepare` then permutes the rows with torch.manual_seed(1).
`voxels` returns the grid coordinates and the devoxelised positions in that row order (a private generator seeded
1 gives the same permutation as the global one; tested), from the part's original positions.

Geometry features (`geometry`, 24 per Gaussian), computed on the CPU in float64 from those two arrays, so encoder
and decoder compute the same values:
  log distance to the 1st, 4th and 16th neighbour and log mean squared distance to the 3 nearest (3DGS's initial
  scale), distances floored at half the grid's smallest step (FCGS's grid can put two Gaussians in one cell);
  the 16 nearest's covariance: 3 log eigenvalues, and n n^T of its normal (smallest) and of its main direction
  (largest), 6 + 6 numbers, sign-free;
  log number of the part's Gaussians in its cell of the grid with 10, 8, 6, 4, 2 low bits dropped (integers, so no
  cell border is rounded two ways; the same 64 ... 16,384 cells per axis as fcgs_headroom's float cells);
then standardised with the part's mean and standard deviation (which the decoder computes too).
"""
import numpy as np
import torch
from torch import nn

from .fcgs_dict import FFN, LOGIT_START, ROW_CHUNK, SIZES, Attention, coded_rows, fcgs_components, row_bits
from .fcgs_entropy import Grids

GROUPS = {"none": [list(range(8))], "cc3": [[0], [1, 2, 3], [4, 5, 6, 7]], "cc8": [[c] for c in range(8)]}
GEOMETRY_DIM = 24
GRID_BITS = 16                                  # gpcc_utils.VOXELIZE_SCALE_FACTOR
CELL_SHIFTS = (10, 8, 6, 4, 2)                  # 64, 256, 1,024, 4,096, 16,384 cells per axis
NEIGHBOURS = 16


# ---------------------------------------------------------------- positions and their features

def voxels(xyz: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(grid coordinates [n, 3] int64, devoxelised positions [n, 3] float32, box min, box max) of one part, in
    `prepare`'s row order (Morton sort, then the permutation of torch seed 1), as the decoder has them."""
    from .fcgs_bridge import fcgs

    fcgs()
    from model.gpcc_utils import devoxelize, sorted_voxels, voxelize

    means = xyz.detach().cpu().numpy().astype(np.float32)
    grid, lo, hi = voxelize(means=means)
    grid = sorted_voxels(voxelized_means=grid)
    positions = devoxelize(voxelized_means=grid, means_min=lo, means_max=hi)
    order = torch.randperm(grid.shape[0], generator=torch.Generator().manual_seed(1)).numpy()
    return grid[order].astype(np.int64), positions[order], lo, hi


def geometry(grid: np.ndarray, positions: np.ndarray, lo: np.ndarray, hi: np.ndarray,
             threads: int = 4) -> torch.Tensor:
    """The 24 standardised features of every row of a part (see the module's docstring), float32 on the CPU."""
    from scipy.spatial import cKDTree

    pts = positions.astype(np.float64)
    n = pts.shape[0]
    k = min(NEIGHBOURS + 1, n)
    dist, idx = cKDTree(pts).query(pts, k=k, workers=threads)
    dist, idx = dist[:, 1:], idx[:, 1:]
    if k < NEIGHBOURS + 1:                      # a part smaller than 17 Gaussians: repeat the farthest
        pad = NEIGHBOURS + 1 - k
        dist = np.concatenate([dist, np.repeat(dist[:, -1:], pad, 1)], 1)
        idx = np.concatenate([idx, np.repeat(idx[:, -1:], pad, 1)], 1)
    step = float(np.min((hi.astype(np.float64) - lo.astype(np.float64)) / (2 ** GRID_BITS - 1)))
    floor = max(step / 2, 1e-12)
    feats = [np.log(np.maximum(dist[:, [0, 3, 15]], floor)),
             np.log(np.maximum((dist[:, :3] ** 2).mean(1, keepdims=True), floor ** 2))]
    nb = pts[idx]                                                           # [n, 16, 3]
    nb = nb - nb.mean(1, keepdims=True)
    evals, evecs = np.linalg.eigh(np.einsum("nki,nkj->nij", nb, nb) / NEIGHBOURS)    # ascending
    feats.append(np.log(np.maximum(evals, floor ** 2)))
    iu = np.triu_indices(3)
    for v in (evecs[:, :, 0], evecs[:, :, 2]):
        feats.append((v[:, :, None] * v[:, None, :])[:, iu[0], iu[1]])
    for shift in CELL_SHIFTS:
        cell = grid >> shift
        side = (2 ** GRID_BITS) >> shift
        key = (cell[:, 0] * side + cell[:, 1]) * side + cell[:, 2]
        _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
        feats.append(np.log(counts[inverse].astype(np.float64))[:, None])
    g = np.concatenate(feats, 1)
    g = (g - g.mean(0)) / (g.std(0) + 1e-6)
    return torch.from_numpy(g.astype(np.float32))


# ---------------------------------------------------------------- the extra component of geo

class GeoExtra(nn.Module):
    """gsclab.fcgs_dict.Extra for geo, with channel groups and the geometry features as options (module docstring).
    The layers are made in Extra's order, so groups "none" without geometry gives Extra's network for a seed."""

    def __init__(self, form: str, groups: str = "none", use_geometry: bool = False, width: int = 256,
                 entries: int = 128, heads: int = 8, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        ctx_dim, hyper_dim, channels = SIZES["geo"]
        self.groups, self.use_geometry, self.form = GROUPS[groups], use_geometry, form
        prefix = channels if len(self.groups) > 1 else 0
        in_dim = ctx_dim + hyper_dim + prefix + len(self.groups) + (GEOMETRY_DIM if use_geometry else 0)
        self.inp = nn.Linear(in_dim, width)
        self.pre = FFN(width, 2 * width)
        if form in ("dict", "dict_frozen"):
            self.read = Attention(width, entries, heads, frozen=form == "dict_frozen", seed=seed + 1)
        elif form == "mlp":                              # as many parameters as the attention and its table
            attention = 3 * (width * width + width) + 4 * width + heads + entries * width
            hidden = max(1, round((attention - width - 2 * width) / (2 * width + 1)))
            self.read = FFN(width, hidden)
        else:
            raise ValueError(form)
        self.post = FFN(width, 2 * width)
        self.skip = nn.Linear(in_dim, width)
        group_width = max(len(g) for g in self.groups)
        self.heads_out = nn.ModuleDict({name: nn.Sequential(nn.Linear(2 * width, width), nn.GELU(),
                                                            nn.Linear(width, group_width))
                                        for name in ("mean", "scale", "logit")})
        nn.init.constant_(self.heads_out["logit"][-1].bias, LOGIT_START)
        nn.init.zeros_(self.heads_out["logit"][-1].weight)

    def query(self, r: dict, j: int) -> torch.Tensor:
        n = r["x"].shape[0]
        parts = [r["ctx"], r["hyper"]]
        if len(self.groups) > 1:
            prefix = torch.zeros_like(r["x"])
            for g in self.groups[:j]:
                prefix[:, g] = r["x"][:, g]
            parts.append(prefix)
        onehot = r["x"].new_zeros(n, len(self.groups))
        onehot[:, j] = 1
        parts.append(onehot)
        if self.use_geometry:
            parts.append(r["g"])
        return torch.cat(parts, -1)

    def forward(self, r: dict):
        mean, scale, logit = (torch.empty_like(r["x"]) for _ in range(3))
        for j, cols in enumerate(self.groups):
            q = self.query(r, j)
            x = self.post(self.read(self.pre(self.inp(q))))
            y = torch.cat([self.skip(q), x], -1)
            k = len(cols)
            mean[:, cols] = self.heads_out["mean"](y)[:, :k]
            scale[:, cols] = nn.functional.softplus(self.heads_out["scale"](y)[:, :k]) + 1e-6
            logit[:, cols] = self.heads_out["logit"](y)[:, :k]
        return mean, scale, logit


# ---------------------------------------------------------------- rows, bits and the decode check of geo

def geo_rows(p: dict, grids: Grids, rows: torch.Tensor, ctx: torch.Tensor, g: torch.Tensor | None) -> dict:
    """The rows `rows` of geo: spatial context, hyperprior symbols, symbols, steps (and the geometry features)."""
    out = {"ctx": ctx, "hyper": p["geo_hyp_q"][rows], "x": p["geo_q"][rows], "q": p["q_geo"][rows]}
    if g is not None:
        out["g"] = g[rows.cpu()].to(ctx.device)
    return out


@torch.no_grad()
def geo_bits(model, p: dict, extra: nn.Module | None = None, g: torch.Tensor | None = None,
             coded: bool = False) -> dict:
    """Ideal bits of geo's rows (and, with `coded`, the bits FCGS's arithmetic coder writes for the same mixture),
    group by group and chunk by chunk, as gsclab.fcgs_dict.stream_bits reads them."""
    grids = Grids(model, p, "geo")
    total, written = 0.0, 0
    for gi in range(4):
        lo, hi = grids.cum[gi], grids.cum[gi + 1]
        if hi <= lo:
            continue
        built = grids.build(gi) if gi > 0 else None
        for i in range(lo, hi, ROW_CHUNK):
            rows = torch.arange(i, min(i + ROW_CHUNK, hi), device=grids.xyz.device)
            ctx = (grids.read(built, grids.xyz[rows]) if built is not None
                   else grids.xyz.new_zeros(len(rows), 12 * grids.width))
            r = geo_rows(p, grids, rows, torch.cat([ctx, grids.freq[rows]], -1), g)
            total += row_bits(model, "geo", r, extra).double().sum().item()
            if coded:
                written += coded_rows(model, "geo", r, extra)
        del built
    return {"ideal": total, "rows": grids.n, **({"coded": written} if coded else {})}


CODER_CHUNK = 100_000


@torch.no_grad()
def decode_check(model, p: dict, extra: nn.Module | None, g_encoder: torch.Tensor | None,
                 g_decoder: torch.Tensor | None) -> dict:
    """Code geo with the mixture (FCGS's spatial and hyperprior components and the extra one) and decode it the way
    a decoder can: spatial groups in order, and within a chunk the extra block's channel groups in order, every
    context rebuilt from what is already decoded (the grids of the earlier spatial groups, the channel prefix) and
    the geometry features the decoder computes itself (`g_decoder`, from its own positions). Whether the decoded
    symbols equal the coded ones, whether the decoder's spatial context and features equalled the encoder's, and
    the bytes written (one file per chunk and channel group)."""
    import tempfile
    from pathlib import Path

    from model.encodings_cuda import decoder_gaussian_mixed_chunk, encoder_gaussian_mixed_chunk

    groups = extra.groups if extra is not None else GROUPS["none"]
    x, q = p["geo_q"], p["q_geo"]
    dec = dict(p)
    xdec = torch.zeros_like(x)
    dec["geo_q"] = xdec                                    # the decoder's view, filled below
    enc_grids, dec_grids = Grids(model, p, "geo"), Grids(model, dec, "geo")
    features_equal = (g_encoder is None) == (g_decoder is None) and \
        (g_encoder is None or torch.equal(g_encoder, g_decoder))
    written, ctx_equal, files = 0, True, 0
    with tempfile.TemporaryDirectory() as folder:
        for gi in range(4):
            lo, hi = enc_grids.cum[gi], enc_grids.cum[gi + 1]
            if hi <= lo:
                continue
            built = (enc_grids.build(gi), dec_grids.build(gi)) if gi > 0 else (None, None)
            for i in range(lo, hi, ROW_CHUNK):
                rows = torch.arange(i, min(i + ROW_CHUNK, hi), device=x.device)
                ctx = []
                for grids, b in zip((enc_grids, dec_grids), built):
                    part = grids.read(b, grids.xyz[rows]) if b is not None else \
                        grids.xyz.new_zeros(len(rows), 12 * grids.width)
                    ctx.append(torch.cat([part, grids.freq[rows]], -1))
                ctx_equal &= torch.equal(ctx[0], ctx[1])
                r_e = geo_rows(p, enc_grids, rows, ctx[0], g_encoder)
                r_d = geo_rows(dec, dec_grids, rows, ctx[1], g_decoder)
                for j, cols in enumerate(groups):
                    cols_t = torch.tensor(cols, device=x.device)
                    lists = []
                    for r in (r_e, r_d):
                        comps = fcgs_components(model, "geo", r)
                        if extra is not None:
                            comps.append(extra(r))
                        probs = torch.softmax(torch.stack([c[2] for c in comps], -1), -1)
                        lists.append(([c[0][:, cols_t].contiguous().view(-1) for c in comps],
                                      [c[1][:, cols_t].contiguous().view(-1) for c in comps],
                                      [probs[:, cols_t, k].contiguous().view(-1) for k in range(len(comps))]))
                    name = str(Path(folder) / f"geo_{gi}_{i}_{j}.b")
                    qc = q[rows][:, cols_t].contiguous().view(-1)
                    written += encoder_gaussian_mixed_chunk(x=x[rows][:, cols_t].contiguous().view(-1),
                                                            mean_list=lists[0][0], scale_list=lists[0][1],
                                                            prob_list=lists[0][2], Q=qc, file_name=name,
                                                            chunk_size=CODER_CHUNK)
                    values = decoder_gaussian_mixed_chunk(mean_list=lists[1][0], scale_list=lists[1][1],
                                                          prob_list=lists[1][2], Q=qc, file_name=name,
                                                          chunk_size=CODER_CHUNK)
                    xdec[rows[:, None], cols_t[None, :]] = values.view(len(rows), len(cols))
                    r_d["x"] = xdec[rows]                  # the decoded groups, for the next group's prefix
                    files += 1
            del built
    return {"symbols_equal": bool(torch.equal(xdec, x)), "context_equal": bool(ctx_equal),
            "features_equal": bool(features_equal), "bytes": written / 8, "files": files}
