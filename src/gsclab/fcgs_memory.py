"""E084 (docs/experiments/E084_fcgs_memory_form.md): a learnt memory of the part's own decoded rows inside FCGS's
mixture (the dictionary theme's "dictionary built while decoding"). E082's reading 1 asked for this form; E083's
readings chose its candidates (the 64 nearest earlier-stage rows in 3D) and its main form (attention from the
positions and the candidates' symbols); the content form (MC) adds the candidates' FM representation.

For a row of coding stage g >= 1 (FCGS's four stages of a part) and one channel group j:
  candidates  K rows of the same stream among the part's rows of stages 0 .. g-1: the K nearest in 3D ("near";
              exact, scipy's cKDTree on float64 positions, the same on both sides of the codec), or K drawn at
              random (the RS-type control); stage-0 rows have none;
  attention   w = mean over heads of softmax_k(q . key_k / sqrt(d) + beta * log(d2_k / d2_1)), the query from
              E069's FM representation y_j of the row (FM frozen), the keys from each candidate's symbols (all
              channels, in steps), its position relative to the row (in units of the nearest candidate's distance),
              its log squared distance relative to the nearest, its stage gap and the group;
  components  K more Gaussian components per symbol: candidate k's symbol as the mean (copy), a width h from y_j
              (in steps), the logit l + log w_k with l from [y_j, attention statistics] (the last layer starts at
              zero weights and bias -8, so the mixture starts as FM's).
Like E082's p_S, the memory part is a Gaussian mixture, so FCGS's arithmetic coder codes it unchanged (more
components in its lists). The "mlp" form (the control of the same parameter count) makes the components' means,
widths and logits from y_j alone. With `content`, each group's keys also read the candidates' FM representation of
that group, through a fixed orthonormal projection to 64 numbers (content_projection), compressed by
sign(v) log(1 + |v|) and stored as fp16 (content_value).

Amended 2026-12-15 before any recorded run (the note's 経過, after the trial's NaN): the reference distance of the
scale-free features is the nearest candidate's, floored at RATIO x the farthest candidate's (exact duplicates and
near-duplicates of a row's position made the offsets ~1e5); the R form's reference is its nearest candidate too
(it was the first one drawn); the content is compressed as above (FM's geo representations overflowed fp16).
"""
import math

import numpy as np
import torch
from torch import nn

from .fcgs_dict import LOGIT_START, SIZES, channel_groups

NEAR = 64
COMPONENTS = 16                        # mixture components per symbol: the candidates of largest weight
EPS = 1e-12
RATIO = 1e-2                           # the reference distance is at least RATIO x the farthest candidate's
STATS = 6                              # attention entropy, largest weight, log d2 of the nearest, stage one-hot
CONTENT = 64                           # the content form: FM's representation of a candidate, projected (fixed)
EVAL_ROWS = 512                        # rows per pass of the head without gradients (the same outputs, less memory)


def content_projection(stream: str, j: int, rep: int = 512, dim: int = CONTENT) -> torch.Tensor:
    """[rep, dim] fixed orthonormal columns (a seeded Gaussian matrix's QR): the content form's projection of FM's
    representation y_j, the same on both sides of the codec."""
    g = torch.Generator().manual_seed(84000 + 10 * ("fea", "feq", "geo").index(stream) + j)
    q, _ = torch.linalg.qr(torch.randn(rep, dim, generator=g, dtype=torch.float64))
    return q.float()


def as_slice(cols: list[int]) -> slice:
    """A channel group's columns (an arithmetic progression: fea 64 in a row, feq every third) as a slice. Indexing by
    it is a view of the same elements; indexing a GPU tensor by a list copies the list to the GPU and waits, each time
    (about 3,300 waits a training step of MC in the trial of 2026-12-15)."""
    cols = list(cols)
    step = cols[1] - cols[0] if len(cols) > 1 else 1
    out = slice(cols[0], cols[-1] + 1, step)
    if list(range(out.start, out.stop, out.step)) != cols:
        raise ValueError(f"not an arithmetic progression: {cols}")
    return out


def group_slices(stream: str) -> list[slice]:
    return [as_slice(cols) for cols in channel_groups(stream)]


def content_value(v: torch.Tensor) -> torch.Tensor:
    """The content form's stored value of a projection v: sign(v) log(1 + |v|) in fp16 (FM's representations reach
    beyond fp16's range: geo's did in the trial of 2026-12-15)."""
    return (torch.sign(v) * torch.log1p(v.abs())).half()


def distance_features(d2: torch.Tensor, diff: torch.Tensor, valid: torch.Tensor) -> dict:
    """The scale-free features of a row's candidates from their squared distances d2 [n, k] and positions relative
    to the row diff [n, k, 3]: the reference r = max(nearest d2, RATIO^2 x farthest d2, EPS); "offsets" diff / sqrt(r)
    (0 for rows without memory; |offsets| <= 1 / RATIO), "logd" log(max(d2, r) / r) (0 .. log 1 / RATIO^2), and
    "log_d2_1" log(nearest d2 + EPS) (the absolute scale, a statistic of the logit head)."""
    d2_min = d2.min(1).values
    ref = torch.maximum(d2_min, RATIO ** 2 * d2.max(1).values).clamp_min(EPS)
    offsets = diff / ref.sqrt()[:, None, None]
    offsets = torch.where(valid[:, None, None], offsets, torch.zeros_like(offsets))
    logd = torch.log(torch.maximum(d2, ref[:, None]) / ref[:, None])
    return {"offsets": offsets, "logd": logd, "log_d2_1": torch.log(d2_min + EPS)}


# ---------------------------------------------------------------- FM's representation

def extra_with_y(extra: nn.Module, r: dict) -> tuple[tuple, list]:
    """E069's Extra.forward (gsclab.fcgs_dict) with its per-group representations: ((mean, scale, logit), [y_j])."""
    mean, scale, logit = (torch.empty_like(r["x"]) for _ in range(3))
    ys = []
    for j, cols in enumerate(extra.groups):
        q = extra.query(r, j)
        x = extra.post(extra.read(extra.pre(extra.inp(q))))
        y = torch.cat([extra.skip(q), x], -1)
        k = len(cols)
        sl = as_slice(cols)
        mean[:, sl] = extra.heads_out["mean"](y)[:, :k]
        scale[:, sl] = nn.functional.softplus(extra.heads_out["scale"](y)[:, :k]) + 1e-6
        logit[:, sl] = extra.heads_out["logit"](y)[:, :k]
        ys.append(y)
    return (mean, scale, logit), ys


# ---------------------------------------------------------------- candidates

class Positions:
    """One stream's coded rows of one part: positions (float64 on the CPU), the stage boundaries `cum`, and the
    KD-trees of the prefixes cum[1], cum[2], cum[3] (built when first asked for)."""

    def __init__(self, xyz: torch.Tensor, cum: list[int], workers: int = 4):
        self.xyz = xyz.detach().double().cpu().numpy()
        self.cum = [int(c) for c in cum]
        self.workers = workers
        self.trees = {}

    def stages(self, rows: np.ndarray) -> np.ndarray:
        return np.searchsorted(np.asarray(self.cum[1:4]), rows, side="right")

    def tree(self, g: int):
        from scipy.spatial import cKDTree

        if g not in self.trees:
            self.trees[g] = cKDTree(self.xyz[: self.cum[g]])
        return self.trees[g]

    def near(self, rows: np.ndarray, k: int = NEAR) -> dict:
        """The k nearest earlier-stage rows in 3D of coded rows `rows`: {"i" int64 [n, k], "d2" float64 [n, k],
        "valid" bool [n], "stage" int64 [n]}, nearest first (-1 and 0 where a row has no memory: stage 0, or fewer
        than k earlier rows)."""
        rows = np.asarray(rows, dtype=np.int64)
        n = rows.shape[0]
        st = self.stages(rows)
        out = {"i": np.full((n, k), -1, dtype=np.int64), "d2": np.zeros((n, k)), "valid": np.zeros(n, dtype=bool),
               "stage": st}
        for g in (1, 2, 3):
            sel = np.nonzero(st == g)[0]
            if len(sel) == 0 or self.cum[g] < k:
                continue
            d, i = self.tree(g).query(self.xyz[rows[sel]], k=k, workers=self.workers)
            out["i"][sel], out["d2"][sel], out["valid"][sel] = i, d ** 2, True
        return self._gaps(out)

    def _gaps(self, out: dict) -> dict:
        """Adds "gap" int64 [n, k]: the row's stage minus the candidate's (1 .. 3; 1 where a row has no memory)."""
        cand = self.stages(np.where(out["i"] >= 0, out["i"], 0))
        out["gap"] = np.where(out["valid"][:, None], out["stage"][:, None] - cand, 1).clip(1, 3)
        return out

    def random(self, rows: np.ndarray, generator: np.random.Generator, k: int = NEAR) -> dict:
        """k earlier-stage rows drawn uniformly (with replacement) per row; the same fields as `near` (the squared
        distances of the drawn rows; not sorted)."""
        rows = np.asarray(rows, dtype=np.int64)
        n = rows.shape[0]
        st = self.stages(rows)
        out = {"i": np.full((n, k), -1, dtype=np.int64), "d2": np.zeros((n, k)), "valid": np.zeros(n, dtype=bool),
               "stage": st}
        for g in (1, 2, 3):
            sel = np.nonzero(st == g)[0]
            if len(sel) == 0 or self.cum[g] < k:
                continue
            i = generator.integers(0, self.cum[g], size=(len(sel), k))
            out["i"][sel] = i
            out["d2"][sel] = ((self.xyz[i] - self.xyz[rows[sel]][:, None, :]) ** 2).sum(-1)
            out["valid"][sel] = True
        return self._gaps(out)

    def offsets(self, rows: np.ndarray, found: dict) -> np.ndarray:
        """[n, k, 3] candidate position minus the row's (zeros where a row has no memory)."""
        rows = np.asarray(rows, dtype=np.int64)
        i = np.where(found["i"] >= 0, found["i"], 0)
        out = self.xyz[i] - self.xyz[rows][:, None, :]
        out[~found["valid"]] = 0.0
        return out


def candidate_features(symbols: torch.Tensor, q: torch.Tensor, found: dict, offsets: np.ndarray, device,
                       content: torch.Tensor | None = None) -> dict:
    """The tensors the head reads for rows with candidates `found` (from Positions.near or .random): the
    candidates' symbols [n, k, C] (actual values: the means) and in steps, scale-free offsets (in units of the
    nearest candidate's distance) and log squared distances relative to the nearest, stage gaps, the row's stage,
    `valid` [n]. `symbols` is the stream's [rows, C] tensor the candidate indices point into; q [C] its steps."""
    i_cpu = torch.as_tensor(np.where(found["i"] >= 0, found["i"], 0))
    i = i_cpu.to(symbols.device)
    valid = torch.as_tensor(found["valid"], device=device)
    # rows without memory read 0 (not row 0's symbols: the decoder may not have decoded row 0 yet; their memory
    # weight is exactly 0, so the bits do not change, and both sides of the codec see the same numbers)
    vals = torch.where(valid[:, None, None], symbols[i].to(device).float(), 0.0)       # [n, k, C]
    d2 = torch.as_tensor(found["d2"], dtype=torch.float32, device=device)
    out = {"values": vals, "steps": vals / q.to(device),
           **distance_features(d2, torch.as_tensor(offsets, dtype=torch.float32, device=device), valid),
           "gap": torch.as_tensor(found["gap"] - 1, device=device), "valid": valid,
           "stage": torch.as_tensor(found["stage"], device=device)}
    if content is not None:                     # [rows, groups, CONTENT] of the stream's rows: the candidates'
        # (the evaluation keeps the store on the CPU: gathered there, only the piece's candidates move)
        c = content[i_cpu if content.device.type == "cpu" else i].to(device).float()
        out["content"] = torch.where(valid[:, None, None, None], c, 0.0)
    return out


# ---------------------------------------------------------------- the head

def attention_parameters(channels: int, width: int, heads: int, key_dim: int, rep: int) -> int:
    """Parameters of the memory form's attention (the key MLP, the query, beta)."""
    feat = channels + 3 + 1 + 3
    return (feat * width + width) + (width * heads * key_dim + heads * key_dim) + (rep * heads * key_dim
                                                                                     + heads * key_dim) + heads


class MemoryHead(nn.Module):
    """One stream's memory head. form "memory" (candidates: near or random) or "mlp" (no candidates; about the
    same number of parameters)."""

    def __init__(self, stream: str, form: str, k: int = NEAR, components: int = COMPONENTS, width: int = 256,
                 key_dim: int = 64, heads: int = 4, rep: int = 512, seed: int = 0, content: bool = False):
        super().__init__()
        torch.manual_seed(seed)
        self.stream, self.form, self.k, self.heads, self.key_dim = stream, form, k, heads, key_dim
        self.components = min(components, k)
        self.content = content and form == "memory"
        channels = SIZES[stream][2]
        self.groups = channel_groups(stream)
        self.slices = [as_slice(cols) for cols in self.groups]
        gw = max(len(g) for g in self.groups)
        self.group_width = gw
        n_groups = len(self.groups)
        if form == "memory":
            feat = channels + 3 + 1 + 3 + (CONTENT if self.content else 0)
            self.key = nn.Sequential(nn.Linear(feat, width), nn.GELU(), nn.Linear(width, heads * key_dim))
            self.query = nn.Linear(rep, heads * key_dim)
            self.beta = nn.Parameter(torch.zeros(heads))
        elif form == "mlp":
            # y -> hidden -> k means per channel, and k mixture weights: as many parameters as the attention
            m = self.components
            hidden = max(1, round((attention_parameters(channels, width, heads, key_dim, rep)
                                   - (rep * m + m) - m * gw) / (rep + 1 + m * gw)))
            self.means = nn.Sequential(nn.Linear(rep, hidden), nn.GELU(), nn.Linear(hidden, m * gw))
            self.weights = nn.Linear(rep, m)
        else:
            raise ValueError(form)
        self.width_head = nn.Sequential(nn.Linear(rep, width), nn.GELU(), nn.Linear(width, gw))
        nn.init.zeros_(self.width_head[-1].weight)
        nn.init.constant_(self.width_head[-1].bias, math.log(math.expm1(0.5)))      # h = 0.5 steps at the start
        self.logit_head = nn.Sequential(nn.Linear(rep + STATS, width), nn.GELU(), nn.Linear(width, gw))
        nn.init.zeros_(self.logit_head[-1].weight)
        nn.init.constant_(self.logit_head[-1].bias, LOGIT_START)

    def keys(self, feats: dict, j: int | None = None) -> torch.Tensor:
        """[n, k, heads, key_dim] keys of the candidates: shared by the channel groups, or (the content form) group
        j's, with the candidates' projected FM representation of group j."""
        n = feats["steps"].shape[0]
        gap = nn.functional.one_hot(feats["gap"].long(), 3).float()
        parts = [feats["steps"], feats["offsets"], feats["logd"][..., None], gap]
        if self.content:
            parts.append(feats["content"][:, :, j])
        return self.key(torch.cat(parts, -1)).view(n, self.k, self.heads, self.key_dim)

    def attention(self, y: torch.Tensor, keys: torch.Tensor, logd: torch.Tensor) -> torch.Tensor:
        """[n, k] weights: the heads' softmax over the candidates, averaged."""
        q = self.query(y).view(y.shape[0], 1, self.heads, self.key_dim)
        a = (q * keys).sum(-1) / math.sqrt(self.key_dim) - self.beta * logd[..., None]        # [n, k, heads]
        return torch.softmax(a, 1).mean(-1)

    def forward(self, ys: list, feats: dict | None, q: torch.Tensor) -> list:
        """Per channel group j: (means [n, m, c_j], width [n, c_j], logit [n, c_j], log w [n, m]) with m the
        components (the m candidates of largest weight, their weights renormalised); q [C] the stream's steps. Rows
        without candidates get the memory logit -1e9 (their bits are FM's). Every row is computed on its own, so
        without gradients (the evaluation, the decoder) the rows go through in passes of EVAL_ROWS: the same
        outputs, a quarter of the activations of the evaluation's pieces (MC's reached the 4 GB cap: 2026-12-15).
        `feats` may also be a function (a, b) -> the features of rows a:b (made pass by pass: the decode check
        keeps two views of a piece's features, which did not fit in 4 GB at once; only without gradients)."""
        n = ys[0].shape[0]
        lazy = callable(feats)
        if lazy and torch.is_grad_enabled():
            raise ValueError("features made pass by pass only without gradients")
        if not lazy and (torch.is_grad_enabled() or n <= EVAL_ROWS):
            return self._forward(ys, feats, q)
        passes = []
        for a in range(0, n, EVAL_ROWS):
            sl = slice(a, min(a + EVAL_ROWS, n))
            f = feats(sl.start, sl.stop) if lazy else (None if feats is None else {k: v[sl] for k, v in feats.items()})
            passes.append(self._forward([y[sl] for y in ys], f, q))
        return [tuple(torch.cat([p[j][t] for p in passes]) for t in range(4)) for j in range(len(self.groups))]

    def _forward(self, ys: list, feats: dict | None, q: torch.Tensor) -> list:
        out = []
        keys = self.keys(feats) if self.form == "memory" and not self.content else None
        for j, cols in enumerate(self.groups):
            y = ys[j]
            c = len(cols)
            n = y.shape[0]
            sl = self.slices[j]
            qj = q[sl]
            if self.form == "memory":
                w_all = self.attention(y, keys if keys is not None else self.keys(feats, j), feats["logd"])
                w, top = torch.topk(w_all, self.components, dim=1)
                w = w / w.sum(-1, keepdim=True)
                means = torch.gather(feats["values"][:, :, sl], 1, top[..., None].expand(n, self.components, c))
                valid = feats["valid"]
                ent = -(w_all * torch.log(w_all.clamp_min(1e-30))).sum(-1, keepdim=True)
                stage = nn.functional.one_hot((feats["stage"].long() - 1).clamp(0, 2), 3).float()
                stats = torch.cat([ent, w_all.max(-1, keepdim=True).values, feats["log_d2_1"][:, None] / 10.0, stage], -1)
            else:
                means = self.means(y).view(n, self.components, self.group_width)[:, :, :c] * qj
                w = torch.softmax(self.weights(y), -1)
                valid = torch.ones(n, dtype=torch.bool, device=y.device)
                stats = y.new_zeros(n, STATS)
            width = (nn.functional.softplus(self.width_head(y)[:, :c]) + 1e-3) * qj
            logit = self.logit_head(torch.cat([y, stats], -1))[:, :c]
            logit = torch.where(valid[:, None], logit, torch.full_like(logit, -1e9))
            out.append((means, width, logit, torch.log(w.clamp_min(1e-30))))
        return out


# ---------------------------------------------------------------- bits

def _normal_mass(x, m, s, q):
    """FCGS's bin mass of one Gaussian (as fcgs_entropy.mixture_bits computes it; the same values). Without the
    distribution's argument checks: each check waits for the GPU (4 per Gaussian, about 5,000 waits per training step
    of MC on the shared GPU, 9 s a step in the trial of 2026-12-15); the trainer checks the step's bits instead."""
    normal = torch.distributions.normal.Normal(m, torch.clamp(s, min=1e-9), validate_args=False)
    return torch.abs(normal.cdf(x + 0.5 * q) - normal.cdf(x - 0.5 * q))


def group_bits(x: torch.Tensor, q: torch.Tensor, base: list, memory: tuple | None) -> torch.Tensor:
    """[n, c] bits of one channel group's symbols x [n, c] (steps q [n, c]) under the base components `base`
    [(mean, scale, logit) each [n, c]] plus, if given, the memory components (means [n, k, c], width [n, c],
    logit [n, c], log w [n, k]): weights softmax over [base logits, logit + log w_k]. Without the memory (or with
    its logit at -1e9) the bits are fcgs_entropy.mixture_bits's."""
    logits = torch.stack([b[2] for b in base], -1)                                   # [n, c, B]
    if memory is not None:
        means, width, logit, logw = memory
        mem_logits = logit[..., None] + logw[:, None, :]                             # [n, c, k]
        probs = torch.softmax(torch.cat([logits, mem_logits], -1), -1)
    else:
        probs = torch.softmax(logits, -1)
    mass = 0
    for b, (m, s, _) in enumerate(base):
        mass = mass + probs[..., b] * _normal_mass(x, m, s, q)
    if memory is not None:
        nb = len(base)
        mm = _normal_mass(x[..., None], means.transpose(1, 2), width[..., None], q[..., None])   # [n, c, k]
        mass = mass + (probs[..., nb:] * mm).sum(-1)
    return -torch.log2(torch.clamp(mass, min=1e-9))
