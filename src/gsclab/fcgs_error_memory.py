"""E091 (docs/experiments/E091_fcgs_error_memory.md): a memory of a part's decoded rows that keeps, beside their symbols,
what the frozen model predicted there. The decoder has it for free: it computed FM's mixture at every row it decoded.

On E069's FM and E084's M (both frozen), a small head ("reader") per stream changes M's mixture of a row's symbol. For a
decoded row k and channel c: v_k its symbol, mu_k the mean of FM's mixture there, sig_k = exp(sum_m pi_m log sqrt(s_m^2 +
1/12)), e_k = v_k - mu_k (steps); mu_p, sig_p the same for the row being coded. The memory is read as two fields:

    z_k = e_k / sig_k               how far off FM was there (its error),
    y_k = (v_k - mu_p) / sig_p      how far the symbol there is from FM's prediction here.

With w_k M's weights of its 16 candidates, A_c its share (logit) and h_c its width, a reader's mixture is

    FM's components     means + sig_p sum_r (del_r D_r + eta_r Y_r), scales x e^b
    the 16 copies       centre_k = mu_p + kap (mu_k - mu_p) + rho (sig_p / sig_k)^tau e_k, width h e^c (written as v_k plus
                        its corrections, whose mu_k - mu_p and e_k stop at FAR steps: about one of FM's predictions in a
                        million is 10^4 steps off or more, and must not move a copy)
    averaged kernels    centre = sum_k u_k centre_k, variance (h e^c e^d)^2 + e^ks sum_k u_k (centre_k - centre)^2
    the shares          logit A + a for the memory; inside it a softmax over the copies and the averaged kernels
    the ranges r        D_r = sum_k u_rk clamp(z_k, -3, 3), l_r = log((sum_k u_rk min(z_k^2, 36) + .05) / 1.05); Y_r, m_r the
                        same of y_k: M's candidates and weights, the 16 and the 64 nearest with equal weights, and (form
                        "att") learnt attentions over the 64 nearest

(del, eta, b, c, a, rho, kap, tau, d, ks, the kernels' logits) come per row and channel:

    const  numbers per channel, b, c and a linear in the l_r, the m_r and their means over the channels (the 16 nearest): the
           forms of hand probes 11 and 12;
    net    const plus a small network shared by the channels, reading FM's representation of the row and these numbers;
    att    net plus the attentions.

Arms: E keeps each row's own prediction (mu_k, sig_k); V, the control, is the same head with the same inputs in which the
prediction for the row being coded stands in for the one at the candidate (mu_k := mu_p, sig_k := sig_p, so z = y), so its
memory keeps symbols only: E can do everything V can. Channels: the symbols that move (fea 16 of 256; the others keep M's
mixture). Rows of stage 0 have no memory and keep FM's bits.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .fcgs_dict import channel_groups
from .fcgs_memory import EVAL_ROWS, NEAR, as_slice, candidate_features, content_value

STREAMS = ("fea", "feq", "geo")
LIVE = {"fea": (20, 69, 85, 108, 125, 126, 132, 137, 145, 156, 167, 173, 213, 219, 237, 252), "feq": tuple(range(48)),
        "geo": tuple(range(8))}
TOP = 16                               # M's components
NEARS = (16, 64)                       # the ranges of the nearest candidates with equal weights
REP = 512                              # numbers of FM's representation y_j
FLOOR = 1e-9                           # as fcgs_memory.group_bits
FORMS = ("const", "net", "att")
FAR = 64.0                             # steps: the errors kept and what corrects a copy stop here
KERNEL_START = -3.0                    # the averaged kernels' logits beside the copies' 0: 5 % of the memory's share or less each
KEEP = {"v": torch.int16, "e": torch.float16, "lk": torch.float16, "y": torch.float16, "lw_all": torch.float16,
        "offsets": torch.float16, "top": torch.uint8, "gap": torch.uint8, "stage": torch.uint8,
        "like": torch.float16, "hue": torch.float16,                       # (gsclab.fcgs_colours)
        "lay": torch.float16, "apart": torch.float16}                      # (gsclab.fcgs_sites)


class Columns:
    """A stream's live channels: `live` (their columns), `group` (each one's channel group) and `member` [C, groups] (the same as
    ones and zeros), and per channel group j `here[j]` (a slice of the live ones), `own[j]` (their places in the group); `sofar`
    [C, groups] averages over the live channels of the groups up to j."""

    def __init__(self, stream: str, device="cpu"):
        self.live = torch.tensor(LIVE[stream], device=device)
        self.here, self.own, group = [], [], [0] * len(LIVE[stream])
        for j, members in enumerate(channel_groups(stream)):
            inside = [(c, members.index(ch)) for c, ch in enumerate(LIVE[stream]) if ch in members]
            self.here.append(as_slice([c for c, _ in inside]))
            self.own.append(torch.tensor([o for _, o in inside], device=device))
            for c, _ in inside:
                group[c] = j
        self.group = torch.tensor(group, device=device)
        groups = torch.arange(len(self.here), device=device)
        self.member = (self.group[:, None] == groups).float()
        upto = (self.group[:, None] <= groups).float()
        self.sofar = upto / upto.sum(0)


# ---------------------------------------------------------------- what the memory keeps of a row

def in_steps(comps: list, q: torch.Tensor, live: torch.Tensor) -> tuple:
    """FM's components (fcgs_dict.fcgs_components and FM's own) on the live channels: (means, log scales, log weights)
    [n, C, components], in steps q [all channels]."""
    ql = q[live]
    m = torch.stack([c[0][:, live] / ql for c in comps], -1)
    ls = torch.log(torch.stack([c[1][:, live].clamp_min(1e-9) / ql for c in comps], -1))
    return m, ls, torch.log_softmax(torch.stack([c[2][:, live] for c in comps], -1), -1)


def moments(m: torch.Tensor, ls: torch.Tensor, lw: torch.Tensor) -> tuple:
    """(mean, log sig) [n, C] of a mixture: sig the weighted geometric mean of its components' scales, each with a step's
    uniform variance 1/12 added."""
    pi = lw.exp()
    return (pi * m).sum(-1), (pi * 0.5 * torch.log(torch.exp(2 * ls) + 1 / 12)).sum(-1)


class Kept:
    """The memory's record of the prediction at the rows decoded so far (rows of stages 0-2 can be candidates): the error
    v - mu and log sig in steps, single rows of fp16 on the card."""

    def __init__(self, rows: int, channels: int, device):
        self.e = torch.zeros(rows, channels, dtype=torch.float16, device=device)
        self.lk = torch.zeros(rows, channels, dtype=torch.float16, device=device)

    def write(self, rows: torch.Tensor, cols, x: torch.Tensor, mu: torch.Tensor, ls: torch.Tensor) -> None:
        """Rows (a slice or indices) and live columns (a slice): their symbols x, FM's mean and log sig, in steps."""
        self.e[rows, cols] = (x - mu).clamp(-FAR, FAR).half()
        self.lk[rows, cols] = ls.half()


def bin_mass(x: torch.Tensor, m: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """The mass of N(m, s) on x's bin (one step wide), from the nearer tail: single precision keeps its digits there."""
    t, s = (x - m).abs(), s * math.sqrt(2.0)
    return 0.5 * (torch.erfc((t - 0.5) / s) - torch.erfc((t + 0.5) / s))


def mixture_bits(x: torch.Tensor, means: torch.Tensor, scales: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """[n, c] bits of the symbols x [n, c] under mixtures [n, c, K], in steps."""
    return -torch.log2((probs * bin_mass(x[..., None], means, scales)).sum(-1).clamp_min(FLOOR))


# ---------------------------------------------------------------- M's part, with the candidates it chose

def memory_part(head, ys: list, feats: dict, q: torch.Tensor) -> list:
    """fcgs_memory.MemoryHead._forward (form memory, no content) for at most EVAL_ROWS rows, per channel group: its outputs
    (means, width, logit, log w), and the candidates of its components (top), log w over the 64 (lw_all) and its statistics."""
    out = []
    keys = head.keys(feats)
    stage = nn.functional.one_hot((feats["stage"].long() - 1).clamp(0, 2), 3).float()
    valid = feats["valid"]
    for j, cols in enumerate(head.groups):
        y, c, n, sl = ys[j], len(cols), ys[j].shape[0], head.slices[j]
        w_all = head.attention(y, keys, feats["logd"])
        w, top = torch.topk(w_all, head.components, dim=1)
        w = w / w.sum(-1, keepdim=True)
        means = torch.gather(feats["values"][:, :, sl], 1, top[..., None].expand(n, head.components, c))
        ent = -(w_all * torch.log(w_all.clamp_min(1e-30))).sum(-1, keepdim=True)
        stats = torch.cat([ent, w_all.max(-1, keepdim=True).values, feats["log_d2_1"][:, None] / 10.0, stage], -1)
        width = (nn.functional.softplus(head.width_head(y)[:, :c]) + 1e-3) * q[sl]
        logit = head.logit_head(torch.cat([y, stats], -1))[:, :c]
        logit = torch.where(valid[:, None], logit, torch.full_like(logit, -1e9))
        out.append(((means, width, logit, torch.log(w.clamp_min(1e-30))), top, torch.log(w_all.clamp_min(1e-30)), stats))
    return out


@torch.no_grad()
def features(stream: str, col: Columns, head, comps: list, ys: list, x_all: torch.Tensor, q: torch.Tensor, found: dict,
             offsets, kept: Kept) -> tuple[dict, list]:
    """What a reader reads of a piece of rows with a memory, all built from what the decoder has: `comps`, `ys` FM's components
    and representations of the rows; `found`, `offsets` their 64 candidates (fcgs_memory.Positions); `kept` the predictions
    recorded at the candidates. Returns (the features, M's (means, width, logit, log w) per channel group). In passes of
    EVAL_ROWS rows, as M's own forward runs without gradients."""
    n, device = ys[0].shape[0], ys[0].device
    m, ls, lw = in_steps(comps, q, col.live)
    total = torch.logsumexp(torch.stack([c[2][:, col.live] for c in comps], -1), -1)
    C = len(col.live)
    out = {"m": m, "ls": ls, "lw": lw, "y": torch.stack([content_value(y) for y in ys], 1),
           "A": torch.empty(n, C, device=device), "h": torch.empty(n, C, device=device)}
    parts, mem = {k: [] for k in ("v", "e", "lk", "logd", "offsets", "gap", "stage", "top", "lw_all", "logw", "stats")}, []
    for a in range(0, n, EVAL_ROWS):
        sl = slice(a, min(a + EVAL_ROWS, n))
        f = candidate_features(x_all, q, {k: v[sl] for k, v in found.items()}, offsets[sl], device)
        i = torch.as_tensor(found["i"][sl], device=device)
        got = memory_part(head, [y[sl] for y in ys], f, q)
        mem.append([g[0] for g in got])
        for j, ((_, width, logit, _), _, _, _) in enumerate(got):
            here, own = col.here[j], col.own[j]
            out["h"][sl, here] = width[:, own] / q[head.slices[j]][own]
            out["A"][sl, here] = logit[:, own] - total[sl][:, here]
        for key, value in (("v", torch.round(f["steps"][:, :, col.live])), ("e", kept.e[i]), ("lk", kept.lk[i]), ("logd", f["logd"]),
                           ("offsets", f["offsets"]), ("gap", f["gap"]), ("stage", f["stage"]),
                           ("top", torch.stack([g[1] for g in got], 1)), ("lw_all", torch.stack([g[2] for g in got], 1).half()),
                           ("logw", torch.stack([g[0][3] for g in got], 1)), ("stats", torch.stack([g[3] for g in got], 1))):
            parts[key].append(value)
        del f, got
    out.update({k: torch.cat(v) for k, v in parts.items()})
    return out, [tuple(torch.cat([p[j][t] for p in mem]) for t in range(4)) for j in range(len(ys))]


def pack(f: dict) -> dict:
    """Features on the CPU in the types the row files keep (KEEP; the others in single precision)."""
    return {k: v.to(KEEP.get(k, torch.float32)).cpu() for k, v in f.items()}


def unpack(f: dict, device) -> dict:
    """Packed features on the device in single precision (indices in int64): the numbers a reader is given everywhere, in the
    training, the evaluation and the decoder."""
    ints = ("top", "gap", "stage")
    return {k: v.to(device, non_blocking=True).to(torch.int64 if k in ints else torch.float32) for k, v in f.items()}


# ---------------------------------------------------------------- the head

class Reader(nn.Module):
    """One stream's head (module text): `own` True is arm E, False its control V."""

    def __init__(self, stream: str, form: str, own: bool, seed: int = 0, hidden: int = 128, rep: int = 48, emb: int = 16,
                 heads: int = 4, key_dim: int = 16):
        super().__init__()
        assert form in FORMS, form
        torch.manual_seed(seed)
        self.stream, self.form, self.own = stream, form, own
        self.col = Columns(stream)
        self.C = len(LIVE[stream])
        self.H = heads if form == "att" else 0
        self.base = 1 + len(NEARS)                           # M's range and the nearest ones
        self.R, self.U = self.base + self.H, 1 + self.H      # ranges, averaged kernels
        self.names = ("b", "c", "a", "rho", "kap", "tau", "d", "ks")
        self.O = len(self.names) + 2 * self.R + self.U       # ..., del and eta per range, the kernels' logits
        self.bias = nn.Parameter(torch.zeros(self.C, self.O))
        with torch.no_grad():
            self.bias[:, self.O - self.U:] = KERNEL_START
        # (b, c, a) from l_M, l_16, l_64, m_M, m_16, m_64 and the means of l_16 and of m_16's over the channels
        self.lin = nn.Parameter(torch.zeros(self.C, 3, 2 * self.base + 2))
        if form != "const":
            self.rep = nn.Linear(REP, rep)
            self.emb = nn.Parameter(0.1 * torch.randn(self.C, emb))
            n_in = rep + emb + 6 + 4 * self.R + 8
            self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                     nn.Linear(hidden, self.O))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        if form == "att":
            self.key_dim = key_dim
            self.query = nn.Linear(rep, heads * key_dim)
            # (no bias at the end: the same key added to every candidate changes nothing)
            self.key = nn.Sequential(nn.Linear(1 + 3 + 3 + 1 + 2, 32), nn.GELU(), nn.Linear(32, heads * key_dim, bias=False))
            self.beta = nn.Parameter(torch.linspace(0.0, 1.0, heads))

    def constants(self) -> list:
        """The numbers per channel (they learn faster than the network)."""
        return [self.bias, self.lin]

    def network(self) -> list:
        own = {id(p) for p in self.constants()}
        return [p for p in self.parameters() if id(p) not in own]

    def _apply(self, fn, recurse=True):                      # the column tables follow the parameters' device
        super()._apply(fn, recurse)
        self.col = Columns(self.stream, self.bias.device)
        return self

    def candidates(self, f: dict) -> dict:
        """The stream's numbers on the live channels: FM's moments of the rows, and at the 64 candidates the errors e, z, z^2 and
        the symbols' distances from the row's own prediction y, y^2. Group j reads its own columns of them (and `seen`)."""
        mu, ls = moments(f["m"], f["ls"], f["lw"])
        far = f["v"] - mu[:, None]
        y = far * torch.exp(-ls[:, None])
        out = {"mu": mu, "lp": ls, "y": y.clamp(-3, 3), "yy": (y ** 2).clamp(max=36)}
        if self.own:
            z = f["e"] * torch.exp(-f["lk"])
            return {**out, "e": f["e"], "lk": f["lk"], "z": z.clamp(-3, 3), "zz": (z ** 2).clamp(max=36)}
        # V: the row's own prediction stands in for the candidate's
        return {**out, "e": far.clamp(-FAR, FAR), "lk": ls[:, None].expand_as(far), "z": out["y"], "zz": out["yy"]}

    def seen(self, s: dict, groups: slice) -> tuple:
        """[n, 64, groups] each candidate's means of min(z^2, 36) and of min(y^2, 36) over the live channels the decoder can
        compare when it codes a group: all of them for E's errors (the candidate is decoded, and so is what FM predicted there),
        those of the groups up to it for y (the row's own later predictions depend on symbols still to come)."""
        yy = s["yy"] @ self.col.sofar[:, groups]
        return (s["zz"].mean(-1, keepdim=True).expand_as(yy) if self.own else yy), yy

    def forward(self, f: dict, j: int | None = None, s: dict | None = None) -> tuple:
        """The mixtures of channel group j's live channels (None: of every live channel; group j's do not read what its decoder
        does not have yet): (means, scales, probabilities) [n, c, K] in steps, K = FM's components, M's 16 copies, the
        averaged kernels."""
        s = self.candidates(f) if s is None else s
        cols, gs = (slice(None), slice(None)) if j is None else (self.col.here[j], slice(j, j + 1))
        at = self.col.group[cols] - (0 if j is None else j)                                        # [c] each channel's group here
        n = f["A"].shape[0]
        mu, lp, h, A = s["mu"][:, cols], s["lp"][:, cols], f["h"][:, cols], f["A"][:, cols]
        c, top, w = mu.shape[1], f["top"][:, gs], f["logw"][:, gs].exp()                           # [n, G, 16]
        G = top.shape[1]
        zz_all, yy_all = self.seen(s, gs)                                                          # [n, 64, G]
        # the ranges as weights of the 64 candidates [n, G, R, 64]: M's, the nearest, the attentions
        near = w.new_zeros(len(NEARS), NEAR)
        for r, k in enumerate(NEARS):
            near[r, :k] = 1.0 / k
        weights = [w.new_zeros(n, G, 1, NEAR).scatter_(-1, top[:, :, None], w[:, :, None]), near.expand(n, G, -1, -1)]
        if self.form != "const":
            y = self.rep(f["y"][:, gs])                                                            # [n, G, rep]
        if self.form == "att":
            shared = torch.cat([f["logd"][..., None], f["offsets"].clamp(-10, 10), nn.functional.one_hot(f["gap"], 3).float()], -1)
            k = torch.cat([shared[:, None].expand(n, G, NEAR, 7), f["lw_all"][:, gs, :, None].clamp_min(-20) / 5,
                           torch.log(zz_all + 0.05).transpose(1, 2)[..., None], torch.log(yy_all + 0.05).transpose(1, 2)[..., None]], -1)
            k = self.key(k).view(n, G, NEAR, self.H, self.key_dim)
            a = (self.query(y).view(n, G, 1, self.H, self.key_dim) * k).sum(-1) / math.sqrt(self.key_dim) \
                - self.beta * f["logd"][:, None, :, None]                                          # [n, G, 64, H]
            u = torch.softmax(a, 2).transpose(2, 3)                                                # [n, G, H, 64]
            weights.append(u)
        weights = torch.cat(weights, 2)
        # the fields' means over the ranges, in one product; each channel takes its group's
        fields = torch.cat([s[k][:, :, cols] for k in ("z", "y", "zz", "yy")], -1)                 # [n, 64, 4c]
        means_ = torch.bmm(weights.reshape(n, G * self.R, NEAR), fields).view(n, G, self.R, 4, c)
        chan = torch.arange(c, device=at.device)
        D, Y, zz, yy = means_.permute(0, 2, 3, 1, 4)[..., at, chan].permute(2, 0, 3, 1)            # [n, c, R] each
        l, m2 = torch.log((zz + 0.05) / 1.05), torch.log((yy + 0.05) / 1.05)
        rows = torch.stack([torch.log((x[:, :TOP].mean(1) + 0.05) / 1.05) for x in (zz_all, yy_all)], -1)[:, at]        # [n, c, 2]
        o = self.bias[cols].expand(n, c, self.O)
        lin = torch.einsum("cof,ncf->nco", self.lin[cols], torch.cat([l[..., :self.base], m2[..., :self.base], rows], -1))
        # M's 16 candidates of each channel's group: symbols, errors, widths [n, c, 16]
        pick, wc = top[:, at], w[:, at]
        v, e, lk = (torch.gather(x[:, :, cols].transpose(1, 2), 2, pick) for x in (f["v"], s["e"], s["lk"]))
        if self.form != "const":
            avg = (wc * v).sum(-1)
            var = (wc * (v - avg[..., None]) ** 2).sum(-1)
            isig = torch.exp(-lp)
            per_channel = torch.stack([lp.clamp(max=6), A.clamp(-15, 15) / 5, torch.log(h), ((avg - mu) * isig).clamp(-6, 6),
                                       ((v[..., 0] - mu) * isig).clamp(-6, 6), (0.5 * torch.log(var + 0.05) - lp).clamp(-6, 6)], -1)
            # (each channel takes its group's y by a product: the gradient of indexing would add up in a varying order on the GPU)
            mine = self.col.member[cols][:, gs] @ y                                                # [n, c, rep]
            x = torch.cat([mine, self.emb[cols].expand(n, c, -1), per_channel, D, Y, l, m2, rows, f["stats"][:, gs][:, at]], -1)
            o = o + self.net(x)
        p = dict(zip(self.names, o[..., :len(self.names)].unbind(-1)))
        b, cc, aa = p["b"] + lin[..., 0], p["c"] + lin[..., 1], p["a"] + lin[..., 2]
        shift, share = o[..., len(self.names): self.O - self.U], o[..., self.O - self.U:]
        # FM's components
        fm_m = f["m"][:, cols] + (torch.exp(lp) * (shift * torch.cat([D, Y], -1)).sum(-1))[..., None]
        fm_s = torch.exp(f["ls"][:, cols] + b.clamp(-4, 4)[..., None])
        A2 = A + aa
        log_fm = nn.functional.logsigmoid(-A2)[..., None] + f["lw"][:, cols]
        # the memory's
        log_mem = nn.functional.logsigmoid(A2)[..., None]
        hh = h * torch.exp(cc.clamp(-4, 4))
        rho, kap, tau = 1 + p["rho"], p["kap"], p["tau"]

        def centres(e_, lk_, v_):
            """mu_p + kap (mu_k - mu_p) + rho (sig_p / sig_k)^tau e_k of candidates [n, c, K], from v_k = mu_k + e_k (kap - 1 and rho
            are what the head gives: 0 and 1 leave the values)."""
            back = kap[..., None] * (v_ - e_ - mu[..., None]).clamp(-FAR, FAR)
            return v_ + back + (rho[..., None] * torch.exp((tau[..., None] * (lp[..., None] - lk_)).clamp(-4, 4)) - 1) * e_

        copies = centres(e, lk, v)                                                                 # [n, c, 16]
        k_m = (wc * copies).sum(-1, keepdim=True)                                                  # M's averaged kernel, [n, c, 1]
        k_v = (wc * (copies - k_m) ** 2).sum(-1, keepdim=True)
        if self.form == "att":
            wide = centres(*(x[:, :, cols].transpose(1, 2) for x in (s["e"], s["lk"], f["v"])))    # [n, c, 64]
            origin = k_m.detach()                                                                  # near them: their squares stay small
            wide = (wide - origin).transpose(1, 2)
            uu = u.reshape(n, G * self.H, NEAR)
            first, second = (torch.bmm(uu, x).view(n, G, self.H, c).permute(0, 2, 1, 3)[..., at, chan].transpose(1, 2)
                             for x in (wide, wide ** 2))                                           # [n, c, H]
            k_m = torch.cat([k_m, origin + first], -1)
            k_v = torch.cat([k_v, (second - first ** 2).clamp_min(0)], -1)
        base = (hh * torch.exp(p["d"].clamp(-6, 4))) ** 2 + 1e-4                                   # at least 0.01 steps wide
        k_s = torch.sqrt(base[..., None] + torch.exp(p["ks"].clamp(-6, 4))[..., None] * k_v)
        inside = torch.log_softmax(torch.cat([torch.zeros_like(share[..., :1]), share], -1), -1)
        means = torch.cat([fm_m, copies, k_m], -1)
        scales = torch.cat([fm_s, hh[..., None].expand(n, c, TOP), k_s], -1)
        logs = torch.cat([log_fm, log_mem + inside[..., :1] + f["logw"][:, gs][:, at], log_mem + inside[..., 1:]], -1)
        return means, scales, logs.exp()

    def bits(self, f: dict, x: torch.Tensor) -> torch.Tensor:
        """[n, C] bits of the rows' live symbols x (steps)."""
        return mixture_bits(x, *self(f))


def model_mixture(f: dict, j: int, col: Columns, memory: bool = True) -> tuple:
    """The frozen mixtures on group j's live channels, as Reader.forward gives them: M's (or, without the memory, FM's)."""
    here = col.here[j]
    n, c = f["A"][:, here].shape
    m, s, lw = f["m"][:, here], f["ls"][:, here].exp(), f["lw"][:, here]
    if not memory:
        return m, s, lw.exp()
    A = f["A"][:, here]
    v = torch.gather(f["v"][:, :, here], 1, f["top"][:, j][..., None].expand(n, TOP, c)).transpose(1, 2)
    return (torch.cat([m, v], -1), torch.cat([s, f["h"][:, here][..., None].expand(n, c, TOP)], -1),
            torch.cat([nn.functional.logsigmoid(-A)[..., None] + lw, nn.functional.logsigmoid(A)[..., None] + f["logw"][:, j][:, None]], -1).exp())
