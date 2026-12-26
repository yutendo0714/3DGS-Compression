"""Decoder-side inference of the copy source in E084's memory (the posterior form; its note is written before any
run that it reads). E084's head gives each symbol x_c of a row's channel group the mixture

    P(x_c) = (1 - M_c) P_FM(x_c) + M_c sum_k wbar_k K_k(x_c)

(M_c the memory's share of the mixture, wbar the attention's weights over the head's 16 components, K_k the bin mass
of a Gaussian at candidate k's symbol with the head's width), and FCGS's coder codes the symbols of a group with these
weights, all at once. A row that copies one candidate is coded better when the decoder infers the source from the
row's symbols decoded before (E084's hand probes of 2026-12-17, dev): the weights are updated block by block,

    C   pi_k proportional to wbar_k exp(beta m_k + tau S^mix_k)                 (the memory's components re-weighed)
    F   (pi_FM, pi_k) proportional to ((1 - M_c) exp(tau S^fm), M_c wbar_k exp(beta m_k + tau S^ker_k))

with S the summed log-likelihoods of the row's symbols decoded before the block (its earlier channel groups and the
earlier blocks of its group) under each hypothesis: S^mix_k under candidate k's mixture (1 - M) P_FM + M K_k, S^ker_k
under its kernel K_k alone, S^fm under P_FM; kept for all 64 candidates, since each group's 16 components differ. m_k
is 1 when candidate k's colour symbols equal the row's (geo only: FCGS decodes fea and feq before geo, so the decoder
knows both; fea rows compare their 256 latent symbols, feq rows their 48 colour symbols). With tau = beta = 0 the C
form is E084's mixture. The F form also moves mass between FM and the memory row by row.

Blocks of `block` channels keep the coder's calls about as full as E084's (FCGS's coder adds about 6 bytes per chunk
of 10,000 symbols: one channel at a time would multiply the chunks); fea stays E084's mixture by default (its symbols
cost about 0.06 bits each, so its chunks' overhead is already 8.4 % of its bits).

The codec order is E084's (gsclab.fcgs_memory_train.decode_check): fea, feq, geo; stages; pieces of 2,048 rows;
channel groups; and here, inside a group of a posterior stream, blocks of channels, each one coder call over the
piece's rows. Everything the weights read is known to the decoder before the block: the head's outputs (from the
earlier groups and the candidates' decoded symbols), the summed log-likelihoods (from the row's decoded symbols) and
the colour ids (from the decoded fea and feq symbols). Each evaluation also gives E084's own mixture's bits (ideal
and coded) and FM's on the same rows: the paired reference.

    python -m gsclab.launch --exp E086 --name <name> --module gsclab.fcgs_posterior --config <abs>/configs/fcgs/e086.yaml \\
        --output <dir> --no-ledger -- mode=evaluate checkpoint=<E084 run>/checkpoint.pt seed=0 scene_set=dev \\
        post_feq=F,0.5,4,0 post_geo=F,0.5,2,6          # per stream 'form,tau,block,beta'; absent: E084's mixture
"""
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import fcgs_bridge as fb
from .fcgs_dict import CODER_CHUNK, STREAMS, _decode_fea_colours, _rows, _stream_tensors
from .fcgs_entropy import Grids, prepare
from .fcgs_memory import EVAL_ROWS, Positions, _normal_mass, candidate_features, group_bits, group_slices

FLOOR = 1e-9                     # group_bits' floor of a symbol's probability
TINY = 1e-300                    # the floor inside the log-likelihoods (float64)
EVAL_CHUNK = 2048                # rows per piece (E084's evaluation and decode check)


@dataclass(frozen=True)
class Posterior:
    """One stream's posterior: its form, temperature, block size and colour lift."""
    form: str = "C"              # "C" (re-weigh the memory's components) or "F" (FM a hypothesis too)
    tau: float = 0.5             # the evidence's temperature
    block: int = 4               # channels per block: the weights change between blocks
    beta: float = 0.0            # the prior lift of a component whose candidate has the row's colour symbols (geo)

    def __post_init__(self):
        assert self.form in ("C", "F") and self.block >= 1 and self.tau >= 0 and self.beta >= 0

    @classmethod
    def of(cls, spec) -> "Posterior | None":
        """'form,tau,block,beta' (e.g. 'F,0.5,2,6'); None, '' or 'none': E084's mixture."""
        if spec is None or str(spec).strip().lower() in ("", "none"):
            return None
        form, tau, block, beta = (str(spec).split(",") + ["0"])[:4]
        return cls(form=form.strip(), tau=float(tau), block=int(block), beta=float(beta))


def plan_of(cfg: dict) -> dict:
    """{stream: Posterior or None} from the config's post_fea, post_feq, post_geo (absent: E084's mixture)."""
    return {s: Posterior.of(cfg.get(f"post_{s}")) for s in STREAMS}


def plan_record(plan: dict) -> dict:
    return {s: (None if v is None else dict(v.__dict__)) for s, v in plan.items()}


# ---------------------------------------------------------------- the weights

def zero_state(rows: int, k: int, device) -> dict:
    """The summed log-likelihoods of nothing decoded yet: {"mix" [rows, k], "kern" [rows, k], "fm" [rows]}."""
    z = torch.zeros(rows, k, dtype=torch.float64, device=device)
    return {"mix": z, "kern": z.clone(), "fm": torch.zeros(rows, dtype=torch.float64, device=device)}


def block_log_weights(post: Posterior, logits: torch.Tensor, logit: torch.Tensor, logw: torch.Tensor, state: dict,
                      top: torch.Tensor, match: torch.Tensor | None) -> torch.Tensor:
    """[p, s, B + m] log-weights (float64) of a block's components: FM's B components, then the memory's m.
    logits [p, s, B] FM's component logits; logit [p, s] the memory's logit; logw [p, m] the head's log-weights over
    its components; state the summed log-likelihoods before the block; top [p, m] the components' candidates (indices
    into the K); match [p, m] (1 where the component's candidate has the row's colours) or None."""
    logits, logit, logw = logits.double(), logit.double(), logw.double()
    whole = torch.logsumexp(torch.cat([logits, logit[..., None]], -1), -1)              # [p, s]
    log_fm = torch.logsumexp(logits, -1) - whole                                        # log (1 - M_c)
    log_mem = logit - whole                                                             # log M_c
    within_fm = torch.log_softmax(logits, -1)                                           # [p, s, B]
    lift = post.beta * match.double() if (match is not None and post.beta) else 0.0
    if post.form == "C":
        log_pi = torch.log_softmax(logw + lift + post.tau * torch.gather(state["mix"], 1, top), -1)   # [p, m]
        return torch.cat([log_fm[..., None] + within_fm, log_mem[..., None] + log_pi[:, None, :]], -1)
    a = log_fm + post.tau * state["fm"][:, None]                                        # [p, s]
    b = log_mem[..., None] + (logw + lift + post.tau * torch.gather(state["kern"], 1, top))[:, None, :]
    z = torch.log_softmax(torch.cat([a[..., None], b], -1), -1)                         # [p, s, 1 + m]
    return torch.cat([z[..., :1] + within_fm, z[..., 1:]], -1)


def block_bits(x: torch.Tensor, q: torch.Tensor, means: list, scales: list, log_w: torch.Tensor) -> torch.Tensor:
    """[p, s] ideal bits of a block's symbols under the components (means, scales: lists of [p, s]) with log-weights
    log_w [p, s, n] (group_bits' floor)."""
    mass = 0
    for k, (m, sc) in enumerate(zip(means, scales)):
        mass = mass + torch.exp(log_w[..., k]) * _normal_mass(x, m, sc, q).double()
    return -torch.log2(torch.clamp(mass, min=FLOOR))


def block_evidence(x: torch.Tensor, q: torch.Tensor, sub: list, width: torch.Tensor, logit: torch.Tensor,
                   values: torch.Tensor) -> dict:
    """The block's summed log-likelihoods once its symbols x [p, s] are decoded, per candidate (values [p, K, s] the
    K candidates' symbols) and under FM: {"mix" [p, K], "kern" [p, K], "fm" [p]} (float64)."""
    logits = torch.stack([c[2] for c in sub], -1)                                       # [p, s, B]
    mass_b = torch.stack([_normal_mass(x, m, sc, q) for m, sc, _ in sub], -1)           # [p, s, B]
    share = torch.softmax(torch.cat([logits, logit[..., None]], -1), -1)[..., -1].double()
    p_fm = (torch.softmax(logits, -1) * mass_b).sum(-1).double()                        # [p, s]
    kern = _normal_mass(x[..., None], values.transpose(1, 2), width[..., None], q[..., None]).double()  # [p, s, K]
    lik = (1 - share)[..., None] * p_fm[..., None] + share[..., None] * kern
    return {"mix": torch.log(lik.clamp_min(TINY)).sum(1), "kern": torch.log(kern.clamp_min(TINY)).sum(1),
            "fm": torch.log(p_fm.clamp_min(TINY)).sum(1)}


def blocks(channels: int, size: int) -> list[slice]:
    return [slice(c, min(c + size, channels)) for c in range(0, channels, size)]


def block_lists(sub: list, mem_j: tuple, cols: slice, log_w: torch.Tensor) -> tuple[list, list, list]:
    """The coder's lists (means, scales, probabilities; each flattened, float32) of a block (columns `cols` of the
    group): FM's components, then the memory's (the candidates' symbols, the head's width)."""
    m = mem_j[0].shape[1]
    means = [mu[:, cols] for mu, _, _ in sub] + [mem_j[0][:, k, cols] for k in range(m)]
    scales = [sc[:, cols] for _, sc, _ in sub] + [mem_j[1][:, cols]] * m
    probs = torch.exp(log_w).float()
    return ([t.contiguous().view(-1) for t in means], [t.contiguous().view(-1) for t in scales],
            [probs[..., k].contiguous().view(-1) for k in range(probs.shape[-1])])


def group_posterior(post: Posterior, x: torch.Tensor, q: torch.Tensor, sub: list, mem_j: tuple, values: torch.Tensor,
                    top: torch.Tensor, state: dict, match: torch.Tensor | None, coder=None) -> tuple:
    """One channel group of a piece under the posterior, block by block, as the decoder runs it.
    x [n, C] the group's symbols (a decoder passes zeros: `coder` returns each block's decoded symbols, filled in
    before the block's bits and evidence), q [n, C], sub FM's components of the group [(mean, scale, logit) [n, C]],
    mem_j the head's (means [n, m, C], width [n, C], logit [n, C], logw [n, m]), values [n, K, C] the candidates'
    symbols, top [n, m], state before the group, match [n, m] or None; coder(cols, x_block, q_block, lists) -> the
    block's decoded symbols, or None (encoding). Returns (ideal bits [n, C] float64, the state after the group, x)."""
    logits = torch.stack([c[2] for c in sub], -1)                                       # [n, C, B]
    bits = torch.zeros(x.shape, dtype=torch.float64, device=x.device)
    for cols in blocks(x.shape[1], post.block):
        log_w = block_log_weights(post, logits[:, cols], mem_j[2][:, cols], mem_j[3], state, top, match)
        if coder is not None:
            got = coder(cols, x[:, cols], q[:, cols], block_lists(sub, mem_j, cols, log_w))
            if got is not None:
                x = x.clone()
                x[:, cols] = got
        m = mem_j[0].shape[1]
        means = [mu[:, cols] for mu, _, _ in sub] + [mem_j[0][:, k, cols] for k in range(m)]
        scales = [sc[:, cols] for _, sc, _ in sub] + [mem_j[1][:, cols]] * m
        bits[:, cols] = block_bits(x[:, cols], q[:, cols], means, scales, log_w)
        ev = block_evidence(x[:, cols], q[:, cols], [(mu[:, cols], sc[:, cols], lg[:, cols]) for mu, sc, lg in sub],
                            mem_j[1][:, cols], mem_j[2][:, cols], values[:, :, cols])
        state = {k: state[k] + ev[k] for k in state}
    return bits, state, x


# ---------------------------------------------------------------- colours and components

def colour_ids(lat_q: torch.Tensor, fe_q: torch.Tensor, mask_fea: torch.Tensor, mask_feq: torch.Tensor,
               device) -> torch.Tensor:
    """[n] int64: each Gaussian's colour id, a 64-bit hash of its colour symbols' bit patterns (fea rows: the 256
    latent symbols, feq rows: the 48 colour symbols; another fixed key per kind). Equal ids mean equal symbols of the
    same kind (two different symbol rows share an id with probability about n^2 / 2^64). The encoder hashes the coded
    symbols and the decoder its decoded ones: the same ids."""
    gen = torch.Generator().manual_seed(84_084)
    ids = torch.zeros(mask_fea.shape[0], dtype=torch.int64)
    for sym, mask in ((lat_q, mask_fea), (fe_q, mask_feq)):
        words = sym.detach().float().cpu().contiguous().view(torch.int32).long()
        key = torch.randint(-2 ** 62, 2 ** 62, (sym.shape[1],), generator=gen, dtype=torch.int64)
        ids[mask.cpu()] = (words * key).sum(1)
    return ids.to(device)


def colour_match(code: torch.Tensor, rows: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
    """[p, K] bool: candidate (cand [p, K] Gaussian indices, -1 for none) has the colour id of its row (rows [p])."""
    return (code[cand.clamp_min(0)] == code[rows][:, None]) & (cand >= 0)


def piece_tops(head, ys: list, feats: dict, groups) -> dict:
    """{j: [n, m]} the components (indices into the candidates) of groups j as the head picks them: its attention,
    pass by pass of EVAL_ROWS rows as its forward runs without gradients, and the m largest weights (torch.topk, as
    the head's forward; the gathered symbols equal its component means: the hand probes counted no difference)."""
    n = feats["values"].shape[0]
    tops = {j: [] for j in groups}
    for a in range(0, n, EVAL_ROWS):
        ps = slice(a, min(a + EVAL_ROWS, n))
        f = {k: v[ps] for k, v in feats.items()}
        keys = head.keys(f)
        for j in tops:
            w_all = head.attention(ys[j][ps], keys, f["logd"])
            tops[j].append(torch.topk(w_all, head.components, dim=1)[1])
    return {j: torch.cat(t) for j, t in tops.items()}


# ---------------------------------------------------------------- the coder

def code_file(x: torch.Tensor, q: torch.Tensor, lists: tuple, name: str) -> int:
    """Bits FCGS's arithmetic coder writes for one call of E084's mixture (its own file, FCGS's format)."""
    from model.encodings_cuda import encoder_gaussian_mixed_chunk

    means, scales, probs = lists
    return encoder_gaussian_mixed_chunk(x=x.contiguous().view(-1), mean_list=means, scale_list=scales, prob_list=probs,
                                        Q=q.contiguous().view(-1), file_name=name, chunk_size=CODER_CHUNK)


def decode_file(q: torch.Tensor, lists: tuple, name: str) -> torch.Tensor:
    from model.encodings_cuda import decoder_gaussian_mixed_chunk

    means, scales, probs = lists
    return decoder_gaussian_mixed_chunk(mean_list=means, scale_list=scales, prob_list=probs,
                                        Q=q.contiguous().view(-1), file_name=name,
                                        chunk_size=CODER_CHUNK).view(q.shape).to(q.dtype)


def _lower(lists: tuple, q: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """FCGS's table of the mixture's CDF over the bins lo .. hi (encodings_cuda.encoder_gaussian_mixed's)."""
    import arithmetic

    total = None
    for m, s, w in zip(*lists):
        part = arithmetic.calculate_cdf(m, s, q, lo, hi) * w.unsqueeze(-1)
        total = part if total is None else total + part
    return torch.clamp(total, min=0.0, max=1.0)


class GroupWriter:
    """One channel group of a piece coded block by block in one file: the group's symbol range once (FCGS's
    header: min and max as float32, and a 32-bit word, counted as FCGS counts its own), then each block's chunk
    lengths (int32) and bytes, FCGS's arithmetic coder (chunks of encodings_cuda.chunk_size_cuda symbols) with the
    block's mixture. The decoder knows each block's symbol count, so its chunk count and byte length follow."""

    def __init__(self, x: torch.Tensor, q: torch.Tensor):
        ints = torch.round(x / q)
        self.lo = ints.min().float().reshape(1)
        self.hi = ints.max().float().reshape(1)
        self.parts = []
        self.bits = 32 * 3

    def block(self, cols, xb: torch.Tensor, qb: torch.Tensor, lists: tuple):
        import arithmetic
        from model.encodings_cuda import chunk_size_cuda

        q = qb.contiguous().view(-1)
        lower = _lower(lists, q, self.lo, self.hi)
        idx = (torch.round(xb.contiguous().view(-1) / q) - self.lo).to(torch.int16)
        stream, cnt = arithmetic.arithmetic_encode(idx, lower, chunk_size_cuda, int(lower.shape[0]), int(lower.shape[1]))
        part = cnt.cpu().numpy().tobytes() + stream.cpu().numpy().tobytes()
        self.parts.append(part)
        self.bits += 8 * len(part)
        return None

    def write(self, name: str) -> None:
        with open(name, "wb") as f:
            f.write(self.lo.cpu().numpy().tobytes() + self.hi.cpu().numpy().tobytes() + np.int32(0).tobytes())
            for part in self.parts:
                f.write(part)


class GroupCounter:
    """GroupWriter's bits without its files (2026-12-26, value-neutral): each block's intervals from gsclab.fcgs_coded_sizes,
    the blocks of a group through FCGS's coder together when `bits` is read."""

    def __init__(self, x: torch.Tensor, q: torch.Tensor):
        from .fcgs_coded_sizes import Sizes

        lo, hi = torch.round(x / q).aminmax()
        self.lo, self.hi, self.files, self.sizes = lo, hi, 0, Sizes(CODER_CHUNK)

    def block(self, cols, xb: torch.Tensor, qb: torch.Tensor, lists: tuple):
        from .fcgs_coded_sizes import intervals

        q = qb.contiguous().view(-1)
        v = torch.round(xb.contiguous().view(-1) / q)
        self.sizes.add("", *intervals(v, self.lo, self.hi, q, *(torch.stack(t, -1) for t in lists)))
        self.files += -(-v.shape[0] // CODER_CHUNK)
        return None

    @property
    def bits(self) -> int:
        return self.sizes.flush().get("", 0) + 96 * (1 - self.files)      # one head for the group, none per block


class GroupReader:
    """The decoder's side of GroupWriter: the range first, then each block in turn."""

    def __init__(self, name: str, device="cuda"):
        with open(name, "rb") as f:
            data = f.read()
        self.lo = torch.tensor(np.frombuffer(data[0:4], dtype=np.float32).copy(), device=device)
        self.hi = torch.tensor(np.frombuffer(data[4:8], dtype=np.float32).copy(), device=device)
        self.data, self.pos = data, 12

    def block(self, cols, xb: torch.Tensor, qb: torch.Tensor, lists: tuple) -> torch.Tensor:
        import arithmetic
        from model.encodings_cuda import chunk_size_cuda

        q = qb.contiguous().view(-1)
        n = q.shape[0]
        chunks = (n + chunk_size_cuda - 1) // chunk_size_cuda
        cnt = np.frombuffer(self.data[self.pos: self.pos + 4 * chunks], dtype=np.int32).copy()
        self.pos += 4 * chunks
        length = int(cnt.sum())
        stream = np.frombuffer(self.data[self.pos: self.pos + length], dtype=np.uint8).copy()
        self.pos += length
        lower = _lower(lists, q, self.lo, self.hi)
        sym = arithmetic.arithmetic_decode(lower, torch.tensor(stream, device=q.device),
                                           torch.tensor(cnt, device=q.device), chunk_size_cuda, n,
                                           int(lower.shape[1])).to(q.device).to(torch.float32)
        return ((sym + self.lo) * q).view(qb.shape).to(qb.dtype)


# ---------------------------------------------------------------- evaluation of whole parts

@torch.no_grad()
def stream_bits(T, model, extra, head, p: dict, s: str, cfg: dict, part_key: str, post: "Posterior | None",
                code: torch.Tensor | None, coded: bool) -> dict:
    """One stream of a part (its stream_view): ideal bits under the posterior ("ideal"), under E084's mixture ("m")
    and FM's own ("fm"); with `coded`, the bits FCGS's coder writes for the posterior's mixture ("coded") and for
    E084's ("coded_m"). T is gsclab.fcgs_memory_train (its pieces, candidates and components)."""
    grids = Grids(model, p, s)
    pos = Positions(grids.xyz, grids.cum)
    _, x_all, _ = _stream_tensors(p, s)
    use = post is not None
    acc = {k: torch.zeros((), dtype=torch.float64, device=x_all.device) for k in ("ideal", "m", "fm")}
    written = {"coded": 0, "coded_m": 0}
    for g in range(4):
        lo, hi = grids.cum[g], grids.cum[g + 1]
        if hi <= lo:
            continue
        built = grids.build(g) if g > 0 else None
        for i in range(lo, hi, EVAL_CHUNK):
            idx = torch.arange(i, min(i + EVAL_CHUNK, hi), device=grids.xyz.device)
            ctx = (grids.read(built, grids.xyz[idx]) if built is not None
                   else grids.xyz.new_zeros(len(idx), 12 * grids.width))
            r = _rows(p, s, grids, idx, torch.cat([ctx, grids.freq[idx]], -1))
            found = T.find(pos, idx.cpu().numpy(), "M", cfg["candidates"],
                           T.candidates_rng(int(cfg["seed"]), f"{part_key}/{g}/{i}", s))
            feats = None
            if found is not None:
                feats = candidate_features(x_all, r["q"][0], found, pos.offsets(idx.cpu().numpy(), found),
                                           x_all.device, None)
            comps, ys = T.base_components(model, extra, s, r)
            mem = head(ys, feats, r["q"][0])
            slices = group_slices(s)
            posterior = use and found is not None
            if posterior:
                tops = piece_tops(head, ys, feats, range(len(slices)))
                state = zero_state(len(idx), feats["values"].shape[1], idx.device)
                match_all = (colour_match(code, idx, torch.as_tensor(found["i"], device=idx.device))
                             if code is not None and use and post.beta else None)
            for j, sl in enumerate(slices):
                x, q = r["x"][:, sl], r["q"][:, sl]
                sub = [(m[:, sl], sc[:, sl], lg[:, sl]) for m, sc, lg in comps]
                mb = group_bits(x, q, sub, mem[j]).double().sum()
                acc["m"] += mb
                acc["fm"] += group_bits(x, q, sub, None).double().sum()
                if coded:
                    cm = T.code_group(x, q, sub, mem[j], s, g, i, j)
                    written["coded_m"] += cm
                if not posterior:                       # E084's mixture: the same symbols, the same file
                    acc["ideal"] += mb
                    if coded:
                        written["coded"] += cm
                    continue
                match = torch.gather(match_all, 1, tops[j]).double() if match_all is not None else None
                writer = GroupCounter(x, q) if coded else None
                bits, state, _ = group_posterior(post, x, q, sub, mem[j], feats["values"][:, :, sl], tops[j], state,
                                                 match, writer.block if coded else None)
                acc["ideal"] += bits.sum()
                if coded:
                    written["coded"] += writer.bits
            del ctx, r, feats, comps, ys, mem
        del built
    out = {k: v.item() for k, v in acc.items()}
    out["rows"] = grids.n
    if coded:
        out.update(written)
    return out


@torch.no_grad()
def part_bits(T, model, extras: dict, heads: dict, xyz, fea, part: int, cfg: dict, part_key: str, plan: dict,
              coded: bool) -> dict:
    rows = slice(part * fb.STEP, (part + 1) * fb.STEP)
    torch.cuda.reset_peak_memory_stats()
    whole = T.parked(prepare(model, xyz[rows].cuda(), fea[rows].cuda()))
    torch.cuda.empty_cache()
    code = colour_ids(whole["lat_q"], whole["fe_q"], whole["mask_fea"], whole["mask_feq"], "cuda") \
        if plan["geo"] is not None and plan["geo"].beta else None
    out = {"gaussians": whole["n"]}
    for s in STREAMS:
        out[s] = stream_bits(T, model, extras[s], heads[s], T.stream_view(whole, s), s, cfg, part_key, plan[s],
                             code if s == "geo" else None, coded)
        torch.cuda.empty_cache()
    out["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
    return out


def evaluate(T, model, extras: dict, heads: dict, scenes: list, cfg: dict, plan: dict, coded: bool,
             log=None, store=None) -> dict:
    """With `store` (gsclab.scene_store): the scenes it holds are not measured again, the others are kept in it."""
    from .fcgs_train import parts_of, scene_id

    out = {}
    for ply in scenes:
        if store is not None and store.has(ply):
            continue
        xyz, fea, count = parts_of(ply, device="cpu")
        parts = [part_bits(T, model, extras, heads, xyz, fea, k, cfg, f"{scene_id(ply)}/{k}", plan, coded)
                 for k in range(count)]
        keys = ("ideal", "m", "fm", "rows") + (("coded", "coded_m") if coded else ())
        out[scene_id(ply)] = {s: {k: sum(p[s][k] for p in parts) for k in keys} for s in STREAMS}
        out[scene_id(ply)]["gaussians"] = sum(p["gaussians"] for p in parts)
        out[scene_id(ply)]["peak_gib"] = max(p["peak_gib"] for p in parts)
        if store is not None:
            store.keep(ply, out[scene_id(ply)])
        if log is not None:
            log(scene_id(ply), out[scene_id(ply)])
        del xyz, fea
        torch.cuda.empty_cache()
    return out if store is None else store.records_of(scenes)


# ---------------------------------------------------------------- the decode check

@torch.no_grad()
def decode_check(T, model, extras: dict, heads: dict, p: dict, cfg: dict, part_key: str, plan: dict) -> dict:
    """The posterior's streams of one prepared part coded and decoded as a decoder can, in E084's order (stages,
    pieces, groups) and block by block: the decoder rebuilds the grids, the memory's candidates and features, the
    head's components, the summed log-likelihoods and the colour ids from what it has decoded. fea is given to the
    decoder (E084's mixture: E084's decode check covers it; the posterior does not change it unless fea is one of the
    posterior's streams, which this check refuses). Per stream: whether the decoded symbols, the spatial context and
    the memory's features equal the encoder's, and the bytes and files written."""
    assert plan["fea"] is None, "the check gives fea to the decoder"
    dec = dict(p)
    dec["fe_q"], dec["geo_q"] = torch.zeros_like(p["fe_q"]), torch.zeros_like(p["geo_q"])
    dec["fe_final"] = torch.zeros_like(p["fe_final"])
    dec["fe_final"][p["mask_fea"]] = _decode_fea_colours(model, p["lat_q"])
    feq_rows = p["mask_feq"].nonzero()[:, 0]
    out = {}
    with tempfile.TemporaryDirectory() as folder:
        for s in ("feq", "geo"):
            post = plan[s]
            hyper, x, q = _stream_tensors(p, s)
            q = torch.ones_like(x) if q is None else q
            xdec = torch.zeros_like(x)
            dec[{"feq": "fe_q", "geo": "geo_q"}[s]] = xdec
            enc_grids, dec_grids = Grids(model, p, s), Grids(model, dec, s)
            pos = Positions(enc_grids.xyz, enc_grids.cum)
            codes = (None, None)
            if s == "geo" and post is not None and post.beta:
                codes = (colour_ids(p["lat_q"], p["fe_q"], p["mask_fea"], p["mask_feq"], x.device),
                         colour_ids(dec["lat_q"], dec["fe_q"], dec["mask_fea"], dec["mask_feq"], x.device))
            written, n_files, ctx_equal, feats_equal, codes_equal = 0, 0, True, True, True
            if codes[0] is not None:
                codes_equal = bool(torch.equal(codes[0], codes[1]))
            for g in range(4):
                lo, hi = enc_grids.cum[g], enc_grids.cum[g + 1]
                if hi <= lo:
                    continue
                built = (enc_grids.build(g), dec_grids.build(g)) if g > 0 else (None, None)
                for i in range(lo, hi, EVAL_CHUNK):
                    rows = torch.arange(i, min(i + EVAL_CHUNK, hi), device=x.device)
                    ctx = []
                    for grids, b in zip((enc_grids, dec_grids), built):
                        part = grids.read(b, grids.xyz[rows]) if b is not None else \
                            grids.xyz.new_zeros(len(rows), 12 * grids.width)
                        ctx.append(torch.cat([part, grids.freq[rows]], -1))
                    ctx_equal &= torch.equal(ctx[0], ctx[1])
                    found = T.find(pos, rows.cpu().numpy(), "M", cfg["candidates"],
                                   T.candidates_rng(int(cfg["seed"]), f"{part_key}/{g}/{i}", s))
                    feats = [None, None]
                    if found is not None:
                        offsets = pos.offsets(rows.cpu().numpy(), found)
                        feats = [candidate_features(v, q[0], found, offsets, x.device, None) for v in (x, xdec)]
                        feats_equal &= all(torch.equal(feats[0][k], feats[1][k]) for k in feats[0])
                    posterior = post is not None and found is not None
                    states = ([zero_state(len(rows), feats[0]["values"].shape[1], x.device) for _ in range(2)]
                              if posterior else None)
                    matches = [None, None]
                    if posterior and codes[0] is not None:
                        cand = torch.as_tensor(found["i"], device=x.device)
                        matches = [colour_match(c, rows, cand) for c in codes]
                    for j, sl in enumerate(group_slices(s)):
                        # each view's FM components and head from its own symbols so far (the decoder's: the
                        # groups it has decoded), as E084's decode check
                        views = [{"ctx": ctx[0], "hyper": hyper[rows], "x": x[rows], "q": q[rows]},
                                 {"ctx": ctx[1], "hyper": hyper[rows], "x": xdec[rows], "q": q[rows]}]
                        made = []
                        for view, f in zip(views, feats):
                            comps, ys = T.base_components(model, extras[s], s, view)
                            mem_j = heads[s](ys, f, view["q"][0])[j]
                            sub = [(m[:, sl], sc[:, sl], lg[:, sl]) for m, sc, lg in comps]
                            top = piece_tops(heads[s], ys, f, (j,))[j] if posterior else None
                            made.append((sub, mem_j, top))
                        name = str(Path(folder) / f"{s}_{g}_{i}_{j}")
                        if not posterior:
                            lists = [T.mixture_lists(sub, mem_j) for sub, mem_j, _ in made]
                            written += code_file(x[rows][:, sl], q[rows][:, sl], lists[0], name + ".b")
                            xdec[rows, sl] = decode_file(q[rows][:, sl], lists[1], name + ".b")
                            n_files += 1
                            continue
                        for v, ((sub, mem_j, top), f) in enumerate(zip(made, feats)):
                            match = torch.gather(matches[v], 1, top).double() if matches[v] is not None else None
                            if v == 0:                    # the encoder: the whole group in one file
                                writer = GroupWriter(x[rows][:, sl], q[rows][:, sl])
                                _, states[0], _ = group_posterior(post, x[rows][:, sl], q[rows][:, sl], sub, mem_j,
                                                                  f["values"][:, :, sl], top, states[0], match,
                                                                  writer.block)
                                writer.write(name + ".b")
                                written += writer.bits
                                n_files += 1
                            else:                         # the decoder: block by block from the file
                                reader = GroupReader(name + ".b", device=x.device)
                                _, states[1], xo = group_posterior(post, torch.zeros_like(x[rows][:, sl]),
                                                                   q[rows][:, sl], sub, mem_j, f["values"][:, :, sl],
                                                                   top, states[1], match, reader.block)
                                xdec[rows, sl] = xo
                    if s == "feq":
                        dec["fe_final"][feq_rows[rows]] = xdec[rows]
                del built
            out[s] = {"symbols_equal": bool(torch.equal(xdec, x)), "context_equal": bool(ctx_equal),
                      "memory_equal": bool(feats_equal), "colour_ids_equal": codes_equal,
                      "bytes": written / 8, "files": n_files}
    out["colours_equal"] = bool(torch.equal(dec["fe_final"], p["fe_final"]))
    return out


# ---------------------------------------------------------------- one run

def scene_list(cfg: dict) -> list:
    from .dl3dv_gs_heldout import plys
    from .fcgs_train import splits
    from .paths import ROOT

    which = cfg.get("scene_set", "dev")
    scenes = splits()["dev"] if which == "dev" else plys(ROOT / which)
    return scenes[: int(cfg["limit"])] if cfg.get("limit") else scenes


def run_evaluate(cfg: dict) -> dict:
    from . import fcgs_memory_train as T
    from .scene_store import SceneStore

    plan = plan_of(cfg)
    model, extras, heads = T.trained_heads(cfg)
    scenes = scene_list(cfg)
    missing = [str(p) for p in scenes if not p.exists()]
    assert not missing, f"scenes missing: {missing}"

    def log(sid, v):
        line = {s: {k: round(100 * (1 - v[s][k] / v[s]["fm"]), 3) for k in ("ideal", "m")} for s in STREAMS}
        print(f"[fcgs_posterior] {sid[:12]} saving vs FM (%): {line}", flush=True)

    store = SceneStore(cfg["data.model_path"], cfg, scenes, [cfg["checkpoint"]])
    return {"plan": plan_record(plan), "seed": int(cfg["seed"]), "checkpoint": cfg["checkpoint"],
            "scene_set": cfg.get("scene_set", "dev"),
            "scenes": evaluate(T, model, extras, heads, scenes, cfg, plan, bool(cfg.get("coded", True)), log, store),
            "scenes_kept_from_earlier_attempts": store.reused}


def run_decode_check(cfg: dict) -> dict:
    from . import fcgs_memory_train as T
    from .fcgs_train import parts_of, scene_id, splits

    plan = plan_of(cfg)
    model, extras, heads = T.trained_heads(cfg)
    rows = min(int(cfg.get("decode_rows", fb.STEP)), fb.STEP)
    out = {}
    for ply in splits()["dev"][: int(cfg.get("dev_scenes", 1))]:
        xyz, fea, _ = parts_of(ply, device="cpu")
        p = prepare(model, xyz[:rows].cuda(), fea[:rows].cuda())
        out[scene_id(ply)] = decode_check(T, model, extras, heads, p, cfg, f"{scene_id(ply)}/0", plan)
        del p
        torch.cuda.empty_cache()
    ok = all(v[s]["symbols_equal"] and v[s]["context_equal"] and v[s]["memory_equal"] and v[s]["colour_ids_equal"]
             for v in out.values() for s in ("feq", "geo")) and all(v["colours_equal"] for v in out.values())
    return {"plan": plan_record(plan), "seed": int(cfg["seed"]), "all_equal": ok, "rows": rows, "dev": out}


def main(argv=None) -> int:
    """GSCLAB_GPU_FRACTION caps the process's GPU memory (beside the other queues)."""
    from .fcgs_memory_train import load_config

    argv = sys.argv[1:] if argv is None else argv
    fraction = os.environ.get("GSCLAB_GPU_FRACTION")
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    cfg = load_config(argv[0], argv[1:])
    out = Path(cfg["data.model_path"])
    info = {"evaluate": run_evaluate, "decode_check": run_decode_check}[cfg.get("mode", "evaluate")](cfg)
    (out / "results.json").write_text(json.dumps({"fcgs": info}, indent=1))
    (out / "per_view.json").write_text(json.dumps({"fcgs": {}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
