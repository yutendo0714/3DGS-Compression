"""The dictionary theme on FCGS (docs/RESEARCH_PLAN.md §7, 2026-12-08): one more mixture component per stream from
a DCAE-style dictionary block, against the same block with an MLP in place of the attention and with the table
frozen at random; FCGS's transform, quantisation and hyperprior encoders stay as released, so every arm codes the
same symbols and decodes the same scene, and only the bits differ.

Rows. With the grid projection (latdim_2_griddim_fea) and the grids frozen, each coded row's spatial context is a
fixed input (`rows_of` computes it once per part, as compress() does), and everything trained reads one row at a
time: the context analysers, the hyperprior decoders, the channel contexts and the extra block. So training draws
rows from many scenes' parts; `row_bits` summed over a part equals `fcgs_entropy.main_bits` (checked in the tests
and the trial).

The block (per stream; DCAE's dictionary-reading block, models/dcae.py, without its 2-D convolutions: FCGS's grid
context already aggregates the neighbours):
  query q = [spatial context, hyperprior symbols, decoded earlier channel groups (zeros after), group one-hot]
  x = Linear(q); x = x + FFN(LN(x))
  attention over the table D (entries x width; LN(D) as V, K = Linear(LN(D)), Q = Linear(LN(x)), heads with a
  learnt scale each from 1, softmax over entries, no 1/sqrt(d)); x = x + Out(A V); x = x + FFN(LN(x))
  y = [Linear(q), Linear(x)] -> separate heads for mean, scale (softplus) and the mixture logit (bias -8 at the
  start, so the arm starts at FCGS's mixture).
Forms: "dict" (table learnt, shared, not sent), "dict_frozen" (table frozen at N(0, 1)), "mlp" (the attention
replaced by an FFN with as many parameters as the attention and the table together).
"""
import math

import torch
from torch import nn

from .fcgs_entropy import Grids, mixture_bits

STREAMS = ("fea", "feq", "geo")
LOGIT_START = -8.0
# Rows evaluated (and coded: one file per chunk) at a time in `stream_bits` and `decode_check`. 32,768 (fcgs_entropy's
# CHUNK) until 12-08 19:29, when E069's first run, after its 80,000 steps, ran out of its 4 GB in the final dev
# evaluation (a part's 256-channel latents with four mixture components and the block's [8 heads x rows x 128]
# attention: 3.55 GiB at the peak in a fresh process). Per row the same arithmetic; a matmul's last bit can depend
# on the number of rows.
ROW_CHUNK = 8192


def channel_groups(stream: str) -> list[list[int]]:
    """The channel groups of compress()'s channel context: fea 4 x 64 channels; feq the 3 colours (columns c::3 of
    the 16 x 3 layout); geo one group (no channel context)."""
    if stream == "fea":
        return [list(range(64 * j, 64 * j + 64)) for j in range(4)]
    if stream == "feq":
        return [list(range(c, 48, 3)) for c in range(3)]
    return [list(range(8))]


SIZES = {"fea": (603, 64, 256), "feq": (603, 24, 48), "geo": (123, 16, 8)}    # spatial context, hyperprior, symbols


def _stream_tensors(p: dict, stream: str) -> tuple:
    """(hyperprior symbols, symbols, steps) of a stream's coded rows."""
    if stream == "fea":
        return p["lat_hyp_q"], p["lat_q"], None
    if stream == "feq":
        return p["fe_hyp_q"], p["fe_q"], p["q_fe"]
    return p["geo_hyp_q"], p["geo_q"], p["q_geo"]


def _rows(p: dict, stream: str, grids: Grids, rows: torch.Tensor, ctx: torch.Tensor) -> dict:
    hyper, x, q = _stream_tensors(p, stream)
    return {"ctx": ctx, "hyper": hyper[rows], "x": x[rows], "q": torch.ones_like(x[rows]) if q is None else q[rows]}


@torch.no_grad()
def rows_of(model, p: dict, keep: float | None = None, generator: torch.Generator | None = None,
            device: str | None = None) -> dict:
    """Per stream, the coded rows of one prepared part (all, or a random share `keep`): spatial context,
    hyperprior symbols, symbols, steps. Only the asked rows' contexts are computed; with `device`, each stream's
    rows move there as soon as they are made (less GPU memory)."""
    out = {}
    for s in STREAMS:
        grids = Grids(model, p, s)
        rows = torch.arange(grids.n, device=grids.xyz.device)
        if keep is not None:
            rows = torch.randperm(grids.n, generator=generator)[: int(round(keep * grids.n))].to(rows.device)
        r = _rows(p, s, grids, rows, grids.context(rows))
        out[s] = r if device is None else {k: v.to(device) for k, v in r.items()}
        del grids
    return out


@torch.no_grad()
def stream_bits(model, p: dict, stream: str, extra: nn.Module | None = None, coded: bool = False) -> dict:
    """Ideal bits of a stream's coded rows (and, with `coded`, the bits FCGS's arithmetic coder writes, one file
    per ROW_CHUNK rows), group by group and chunk by chunk: each group's grids are built once."""
    grids = Grids(model, p, stream)
    total, written = 0.0, 0
    for g in range(4):
        lo, hi = grids.cum[g], grids.cum[g + 1]
        if hi <= lo:
            continue
        built = grids.build(g) if g > 0 else None
        for i in range(lo, hi, ROW_CHUNK):
            rows = torch.arange(i, min(i + ROW_CHUNK, hi), device=grids.xyz.device)
            ctx = (grids.read(built, grids.xyz[rows]) if built is not None
                   else grids.xyz.new_zeros(len(rows), 12 * grids.width))
            r = _rows(p, stream, grids, rows, torch.cat([ctx, grids.freq[rows]], -1))
            total += row_bits(model, stream, r, extra).double().sum().item()
            if coded:
                written += coded_rows(model, stream, r, extra)
        del built
    return {"ideal": total, "rows": grids.n, **({"coded": written} if coded else {})}


@torch.no_grad()
def coded_rows(model, stream: str, r: dict, extra: nn.Module | None = None) -> int:
    """Bits FCGS's arithmetic coder writes for rows r with the same mixture (all components in its lists)."""
    import tempfile

    comps = fcgs_components(model, stream, r)
    if extra is not None:
        comps.append(extra(r))
    probs = torch.softmax(torch.stack([c[2] for c in comps], -1), -1)
    with tempfile.TemporaryDirectory() as folder:
        return encode_mixed_chunks(
            r["x"].contiguous().view(-1), [c[0].contiguous().view(-1) for c in comps],
            [c[1].contiguous().view(-1) for c in comps], [probs[..., k].contiguous().view(-1) for k in range(len(comps))],
            r["q"].contiguous().view(-1), folder, stream, chunk=100_000)


# The CDF table of `encode_mixed` is at most this many bytes at a time (2026-12-21, value-neutral: the same bytes as
# FCGS's encoder). FCGS's encoder_gaussian_mixed builds the table [symbols x levels] of a whole file (100,000 symbols
# in coded_rows) and holds up to four such tables at once (the running sum, the last component's weighted table, the
# next one's calculate_cdf output and its weighted copy); on heldout100b at lambda 1e-4 a file spanning 954 levels made
# 364 MiB tables, and E077's FM evaluation ran out of its 3.5 GB there (12-21 09:43, W&B wi5d5fsb). Here at most one
# group's table (whole runs of the coder, at least one) and three blocks of half this size: about 2.5 x this at most.
CDF_BLOCK_BYTES = 64 * 2 ** 20


@torch.no_grad()
def encode_mixed(x: torch.Tensor, means: list, scales: list, probs: list, q: torch.Tensor, path: str) -> int:
    """FCGS's encoder_gaussian_mixed (model/encodings_cuda.py) byte for byte: the same file and bit count, with a
    small table. FCGS's coder (arithmetic_encode) codes each run of chunk_size_cuda symbols on its own, from those
    symbols' rows of the table, and joins the runs' bytes and counts in order; here the runs are coded a group at a
    time (whole runs, a table of at most CDF_BLOCK_BYTES, at least one run), each group's table filled in blocks of
    rows, and the groups' bytes and counts joined in order. Each row's CDF depends only on that row (calculate_cdf's
    kernel) and the mixture's sum and clamp are elementwise, in FCGS's order: no value changes."""
    import numpy as np

    import arithmetic
    from model.encodings_cuda import chunk_size_cuda

    assert x.dim() == 1 and q.shape == x.shape and all(t.shape == x.shape for t in (*means, *scales, *probs))
    ints = torch.round(x / q)
    hi_t, lo_t = ints.max(), ints.min()
    lo, hi = (int(v) for v in torch.stack([lo_t, hi_t]).tolist())   # FCGS passes the tensors: int() of each
    n, levels = x.shape[0], hi - lo + 2
    idx = (ints - lo_t).to(torch.int16)
    group = max(1, CDF_BLOCK_BYTES // (4 * levels) // chunk_size_cuda) * chunk_size_cuda
    block = max(1, CDF_BLOCK_BYTES // 2 // (4 * levels))
    streams, counts = [], []
    for g in range(0, n, group):
        h = min(g + group, n)
        lower = torch.empty((h - g, levels), dtype=torch.float32, device=x.device)
        for i in range(g, h, block):
            j = min(i + block, h)
            total = None
            for m, s, w in zip(means, scales, probs):
                part = arithmetic.calculate_cdf(m[i:j], s[i:j], q[i:j], lo, hi) * w[i:j].unsqueeze(-1)
                if total is None:
                    total = part
                else:
                    total += part
                del part
            torch.clamp(total, min=0.0, max=1.0, out=lower[i - g:j - g])
            del total
        stream, cnt = arithmetic.arithmetic_encode(idx[g:h], lower, chunk_size_cuda, h - g, levels)
        streams.append(stream.cpu().numpy().tobytes())
        counts.append(cnt.cpu().numpy().tobytes())
        del lower
    cnt_bytes = b"".join(counts)
    stream_bytes = b"".join(streams)
    with open(path, "wb") as f:
        f.write(lo_t.to(torch.float32).cpu().numpy().tobytes())
        f.write(hi_t.to(torch.float32).cpu().numpy().tobytes())
        f.write(np.array([len(cnt_bytes)]).astype(np.int32).tobytes())
        f.write(cnt_bytes)
        f.write(stream_bytes)
    return (len(stream_bytes) + len(cnt_bytes)) * 8 + 32 * 3


@torch.no_grad()
def encode_mixed_chunks(x: torch.Tensor, means: list, scales: list, probs: list, q: torch.Tensor, folder: str,
                        name: str, chunk: int) -> int:
    """FCGS's encoder_gaussian_mixed_chunk with encode_mixed: files <folder>/<name>_<c>.b of `chunk` symbols each."""
    from pathlib import Path

    total = 0
    for c, i in enumerate(range(0, x.shape[0], chunk)):
        j = i + chunk
        total += encode_mixed(x[i:j], [m[i:j] for m in means], [s[i:j] for s in scales], [w[i:j] for w in probs],
                              q[i:j], str(Path(folder) / f"{name}_{c}.b"))
    return total


def fcgs_components(model, stream: str, r: dict):
    """FCGS's own components for rows r: [(mean, scale, logit)] (spatial, hyperprior[, channel])."""
    width = SIZES[stream][2]
    analyser = {"fea": model.context_analyzer_fea, "feq": model.context_analyzer_feq,
                "geo": model.context_analyzer_geo}[stream]
    hyper = {"fea": model.Decoder_fea_hyp, "feq": model.Decoder_feq_hyp, "geo": model.Decoder_geo_hyp}[stream]
    out = [torch.split(analyser(r["ctx"]), [width] * 3, -1), torch.split(hyper(r["hyper"]), [width] * 3, -1)]
    if stream == "fea":
        out.append(model.fea_channel_ctx.forward(r["x"]))
    elif stream == "feq":
        out.append(model.feq_channel_ctx.forward(r["x"]))
    return out


def row_bits(model, stream: str, r: dict, extra: nn.Module | None = None) -> torch.Tensor:
    """Bits of each row (summed over its symbols) under FCGS's mixture, plus the extra component if given."""
    comps = fcgs_components(model, stream, r)
    if extra is not None:
        comps.append(extra(r))
    means, scales, logits = ([c[i] for c in comps] for i in range(3))
    return mixture_bits(r["x"], means, scales, logits, r["q"]).sum(-1)


class FFN(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.net = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, x):
        return x + self.net(self.norm(x))


class Attention(nn.Module):
    """DCAE's reading of the dictionary: multi-head, LN(D) as V, a learnt scale per head (from 1)."""

    def __init__(self, width: int, entries: int, heads: int, frozen: bool, seed: int):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.table = nn.Parameter(torch.randn(entries, width, generator=generator), requires_grad=not frozen)
        self.norm_x, self.norm_d = nn.LayerNorm(width), nn.LayerNorm(width)
        self.q, self.k, self.out = nn.Linear(width, width), nn.Linear(width, width), nn.Linear(width, width)
        self.scale = nn.Parameter(torch.ones(heads))
        self.heads = heads
        self.last_weights = None

    def forward(self, x):
        n, w = x.shape
        h, d = self.heads, w // self.heads
        v = self.norm_d(self.table)                                   # [E, w]
        k = self.k(v).view(-1, h, d).transpose(0, 1)                  # [h, E, d]
        q = self.q(self.norm_x(x)).view(n, h, d).transpose(0, 1)      # [h, n, d]
        a = torch.softmax(q @ k.transpose(1, 2) * self.scale[:, None, None], -1)   # [h, n, E]
        if torch.is_grad_enabled():              # for the training log (entries in use); not kept in evaluation
            self.last_weights = a.detach()
        y = (a @ v.view(-1, h, d).transpose(0, 1)).transpose(0, 1).reshape(n, w)
        return x + self.out(y)


class Extra(nn.Module):
    """The extra mixture component of one stream: (mean, scale, logit) for every symbol of a row."""

    def __init__(self, stream: str, form: str, width: int = 256, entries: int = 128, heads: int = 8, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        ctx_dim, hyper_dim, channels = SIZES[stream]
        self.groups = channel_groups(stream)
        prefix = channels if len(self.groups) > 1 else 0
        in_dim = ctx_dim + hyper_dim + prefix + len(self.groups)
        self.form = form
        self.inp = nn.Linear(in_dim, width)
        self.pre = FFN(width, 2 * width)
        if form in ("dict", "dict_frozen"):
            self.read = Attention(width, entries, heads, frozen=form == "dict_frozen", seed=seed + 1)
        elif form == "mlp":                              # as many parameters as the attention and its table
            attention = 3 * (width * width + width) + 4 * width + heads + entries * width     # Q, K, out, 2 LN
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


def parameter_counts(extra: nn.Module) -> dict:
    learnt = sum(p.numel() for p in extra.parameters() if p.requires_grad)
    fixed = sum(p.numel() for p in extra.parameters() if not p.requires_grad)
    return {"learnt": learnt, "fixed": fixed}


def effective_entries(weights: torch.Tensor) -> float:
    """exp(entropy) of the mean attention over rows and heads (a diagnostic, not a criterion)."""
    p = weights.mean((0, 1))
    return float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()))


@torch.no_grad()
def side_bits(model, p: dict) -> dict:
    """The streams every arm shares, coded as compress() codes them: the positions (G-PCC, tmc3), the mask and the
    three hyperprior streams (FCGS's factorised models). Needs gsclab.fcgs_bridge.fcgs(gpcc=True) first."""
    import tempfile
    from pathlib import Path

    import model.FCGS_model as fm
    from model.encodings_cuda import encoder, encoder_factorized_chunk

    out = {}
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        size = fm.compress_gaussian_params(gaussian_params=p["xyz_sorted"], bin_path=str(folder / "xyz_gpcc.bin"))
        out["xyz"] = size[-1]["file_size"]["total"] * 8 * 1024 * 1024
        out["mask"] = encoder(x=p["mask_fea"].float()[:, None], file_name=str(folder / "mask.b"))
        for name, x, prior in (("fea_hyp", p["lat_hyp_q"], model.EF_fea), ("feq_hyp", p["fe_hyp_q"], model.EF_feq),
                               ("geo_hyp", p["geo_hyp_q"], model.EF_geo)):
            out[name] = encoder_factorized_chunk(x=x, lower_func=prior._logits_cumulative, Q=model.Q,
                                                 file_name=str(folder / f"{name}.b"))
    return out



CODER_CHUNK = 100_000


def _decode_fea_colours(model, lat: torch.Tensor) -> torch.Tensor:
    """The colours FCGS decodes from the latent (Decoder_fea and its heads), in the same row pieces as `prepare`
    (another piece size can change the last bit of a matmul)."""
    from .fcgs_entropy import _rows_apply

    def decode(z):
        h = model.Decoder_fea(z)
        return torch.cat([model.head_f_dc(h), model.head_f_rst(h)], -1)

    return _rows_apply(decode, lat)


@torch.no_grad()
def decode_check(model, p: dict, extras: dict | None = None) -> dict:
    """Code every stream of one prepared part with the mixture (FCGS's components plus the extra one, if any) and
    decode it the way a decoder can, in FCGS's order (fea, feq, geo; spatial groups; channel groups): every context
    (the grids of the earlier groups, the channel prefix, the extra block's query) is rebuilt from values already
    decoded. Per stream: whether the decoded symbols equal the coded ones, whether the decoder's spatial context
    equalled the encoder's, and the bytes written (one file per chunk of rows and channel group)."""
    import tempfile
    from pathlib import Path

    from model.encodings_cuda import decoder_gaussian_mixed_chunk, encoder_gaussian_mixed_chunk

    extras = extras or {}
    dec = dict(p)
    dec["lat_q"], dec["fe_q"], dec["geo_q"] = (torch.zeros_like(p[k]) for k in ("lat_q", "fe_q", "geo_q"))
    dec["fe_final"] = torch.zeros_like(p["fe_final"])
    feq_rows = p["mask_feq"].nonzero()[:, 0]
    out = {}
    with tempfile.TemporaryDirectory() as folder:
        for s in STREAMS:
            hyper, x, q = _stream_tensors(p, s)
            q = torch.ones_like(x) if q is None else q
            xdec = torch.zeros_like(x)
            dec[{"fea": "lat_q", "feq": "fe_q", "geo": "geo_q"}[s]] = xdec          # the decoder's view, filled below
            enc_grids, dec_grids = Grids(model, p, s), Grids(model, dec, s)
            groups = channel_groups(s)
            written, ctx_equal, n_files = 0, True, 0
            for g in range(4):
                lo, hi = enc_grids.cum[g], enc_grids.cum[g + 1]
                if hi <= lo:
                    continue
                built = (enc_grids.build(g), dec_grids.build(g)) if g > 0 else (None, None)
                for i in range(lo, hi, ROW_CHUNK):
                    rows = torch.arange(i, min(i + ROW_CHUNK, hi), device=x.device)
                    ctx = []
                    for grids, b in zip((enc_grids, dec_grids), built):
                        part = grids.read(b, grids.xyz[rows]) if b is not None else \
                            grids.xyz.new_zeros(len(rows), 12 * grids.width)
                        ctx.append(torch.cat([part, grids.freq[rows]], -1))
                    ctx_equal &= torch.equal(ctx[0], ctx[1])
                    for j, cols in enumerate(groups):
                        cols_t = torch.tensor(cols, device=x.device)
                        r_e = {"ctx": ctx[0], "hyper": hyper[rows], "x": x[rows], "q": q[rows]}
                        r_d = {"ctx": ctx[1], "hyper": hyper[rows], "x": xdec[rows], "q": q[rows]}
                        lists = []
                        for r in (r_e, r_d):
                            comps = fcgs_components(model, s, r)
                            if s in extras:
                                comps.append(extras[s](r))
                            probs = torch.softmax(torch.stack([c[2] for c in comps], -1), -1)
                            lists.append(([c[0][:, cols_t].contiguous().view(-1) for c in comps],
                                          [c[1][:, cols_t].contiguous().view(-1) for c in comps],
                                          [probs[:, cols_t, k].contiguous().view(-1) for k in range(len(comps))]))
                        name = str(Path(folder) / f"{s}_{g}_{i}_{j}.b")
                        qc = q[rows][:, cols_t].contiguous().view(-1)
                        written += encoder_gaussian_mixed_chunk(x=x[rows][:, cols_t].contiguous().view(-1),
                                                                mean_list=lists[0][0], scale_list=lists[0][1],
                                                                prob_list=lists[0][2], Q=qc, file_name=name,
                                                                chunk_size=CODER_CHUNK)
                        values = decoder_gaussian_mixed_chunk(mean_list=lists[1][0], scale_list=lists[1][1],
                                                              prob_list=lists[1][2], Q=qc, file_name=name,
                                                              chunk_size=CODER_CHUNK)
                        xdec[rows[:, None], cols_t[None, :]] = values.view(len(rows), len(cols))
                        n_files += 1
                    if s == "feq":                       # later groups' grids read these decoded colours
                        dec["fe_final"][feq_rows[rows]] = xdec[rows]
                del built
            if s == "fea":
                dec["fe_final"][p["mask_fea"]] = _decode_fea_colours(model, xdec)
            elif s == "feq":
                dec["fe_final"][p["mask_feq"]] = xdec
            out[s] = {"symbols_equal": bool(torch.equal(xdec, x)), "context_equal": bool(ctx_equal),
                      "bytes": written / 8, "files": n_files}
    out["colours_equal"] = bool(torch.equal(dec["fe_final"], p["fe_final"]))
    return out
