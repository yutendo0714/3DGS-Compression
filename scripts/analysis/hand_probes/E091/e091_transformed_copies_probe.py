"""E091 hand probe 6 (descriptive; E091's criteria are unchanged): copies up to a transformation that the row's own decoded symbols
choose. Over probe 3's head EPA (frozen), on E091's rows of dev's first parts.

A 3D Gaussian has more than one set of numbers: turned by a rotation g of the cube (24 of them) in its own frame, with its three
scales permuted alike, it is the same ellipsoid, q' = q g and s'_i = s_pi(i). Two alike neighbours may be written in different
frames, and the copy of one is then no copy of the other. And a neighbour's numbers may fit up to a factor (the norm of a raw
quaternion, the strength of a colour), as the local illumination compensation of video coding has it.

Before block b (b >= 1) the candidates are (k, g): the row's TOP nearest-by-M candidates k (largest lw_all of the block's own channel
group: a later group's weights know this one's symbols, which the first run's mean over the groups let through), g one of the
transformations. With D_kg = sum over the prefix of min((x - c_kg)^2 / s_c^2, 9), s_c the median of FM's sig,

    G_c(x) = sum_kg u_kg N(x; c_kg,c, (kappa_c h_c)^2),   u prop. to exp(alpha lw_k + beta_class(g) - T D_kg / 2),
    P' = (1 - B) P_EPA + B G,   logit B = b0_c + b1 log(1 + D_min / |prefix|) + b2 log |prefix|

  geo   id     the control: the candidates as they are
        turn   all 24 rotations g (the sign of q' so that its first number is positive, as the scenes' quaternions have it)
        norm   as they are, the rotation's second block times a_k = (sum x c + r) / (sum c c + r) over its decoded first block
        both   turned and scaled
  feq, fea   id     the control
             factor every channel times a_k = (sum x c / s^2 + r) / (sum c^2 / s^2 + r) over the prefix, between 1/4 and 4
             factorhue   feq only: the sums over the prefix's channels of the same colour channel weigh more (a learnt factor)

The constants (alpha, beta, T, kappa, the b's, r) are learnt on half of the scenes and measured on the other half, both ways.

Usage (PYTHONPATH src): python e091_transformed_copies_probe.py device cap_gb rows_dir readers.pt out.json [rows [steps [scenes [streams]]]]
"""
import itertools
import json
import math
import sys
import time
from pathlib import Path

import torch

from gsclab.fcgs_combined_reader import CombinedReader
from gsclab.fcgs_error_memory import FLOOR, STREAMS, bin_mass, unpack

TOP, CAP = 16, 9.0
KINDS = {"geo": ("id", "turn", "norm", "both"), "feq": ("id", "factor", "factorhue"), "fea": ("id", "factor")}


def qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Quaternion products (w, x, y, z)."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def rotation(q: torch.Tensor) -> torch.Tensor:
    """The rotation matrix of a quaternion of any norm."""
    w, x, y, z = (q / q.norm(dim=-1, keepdim=True)).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def cube() -> tuple:
    """The 24 rotations of the cube: quaternions g [24, 4], the scales' order pi [24, 3] (s' = s[pi]), and their class: 0 the
    identity, 1 a quarter turn about an axis, 2 a half turn about an axis, 3 a half turn about a diagonal of a face, 4 a third
    of a turn."""
    r = math.sqrt(0.5)
    out = []
    for q in itertools.product((-1.0, -r, -0.5, 0.0, 0.5, r, 1.0), repeat=4):
        if abs(sum(a * a for a in q) - 1) < 1e-9 and next(a for a in q if a) > 0:
            out.append(q)
    g = torch.tensor(sorted(out, reverse=True), dtype=torch.float64)
    g = g[(rotation(g) - rotation(g).round()).abs().amax((1, 2)) < 1e-9]    # (1/2, 1/2, sqrt 1/2, 0) and its like are no turns of the cube
    P = rotation(g).round()
    assert len(g) == 24 and torch.allclose(P, rotation(g), atol=1e-9)
    pi = P.abs().argmax(1)                                                 # the row of the one in each column: P e_i = +- e_pi(i)
    w = g[:, 0].abs()
    kind = torch.where(w > 0.99, 0, torch.where((w - r).abs() < 0.01, 1, torch.where((w - 0.5).abs() < 0.01, 4,
                       torch.where((g.abs() > 0.99).any(1), 2, 3))))
    # the same ellipsoid: R diag(s) R^T
    q, s = torch.randn(5, 1, 4, dtype=torch.float64), torch.rand(5, 1, 3, dtype=torch.float64) + 0.1
    a, b = rotation(qmul(q, g[None])), rotation(q)
    cov = lambda R, d: R @ torch.diag_embed(d) @ R.transpose(-1, -2)       # noqa: E731
    assert torch.allclose(cov(a, s[:, 0][:, pi]), cov(b, s).expand(5, 24, 3, 3), atol=1e-9)
    return g.float(), pi, kind


@torch.no_grad()
def scene_rows(reader, item: dict, stream: str, rows: int, device: str) -> dict:
    v = item[stream]
    n = v["x"].shape[0]
    at = torch.linspace(0, n - 1, min(rows, n)).long()
    out = {k: [] for k in ("p", "p_fm", "h", "v", "lw")}
    for i in range(0, len(at), 512):
        pick = at[i: i + 512]
        f, x = unpack({k: t[pick] for k, t in v["f"].items()}, device), v["x"][pick].to(device).float()
        means, scales, probs = reader(f, x)
        out["p"].append((probs * bin_mass(x[..., None], means, scales)).sum(-1).clamp_min(FLOOR).cpu())
        out["p_fm"].append((f["lw"].exp() * bin_mass(x[..., None], f["m"], f["ls"].exp())).sum(-1).clamp_min(FLOOR).cpu())
        out["h"].append(f["h"].cpu())
        lw, k = f["lw_all"].topk(TOP, -1)                                  # [n, G, TOP], per channel group
        G, C = lw.shape[1], x.shape[1]
        out["v"].append(torch.gather(f["v"][:, None].expand(-1, G, -1, -1), 2, k[..., None].expand(-1, -1, -1, C)).to(torch.int16).cpu())
        out["lw"].append(lw.cpu())
    res = {k: torch.cat(t) for k, t in out.items()}
    res["x"] = v["x"][at].float()
    return res


class Extra(torch.nn.Module):
    """The constants of one kind of added component."""

    def __init__(self, stream: str, kind: str, order, sig: torch.Tensor, group):
        super().__init__()
        C = len(order.of)
        self.stream, self.kind, self.sig = stream, kind, sig
        self.of, self.before, self.group = order.of, order.before, order.group
        self.g, self.pi, self.cls = group
        self.hue = torch.arange(C, device=sig.device) % 3
        self.b0 = torch.nn.Parameter(torch.full((C,), -3.0))
        self.b = torch.nn.Parameter(torch.zeros(2))
        self.t = torch.nn.Parameter(torch.tensor(0.0))
        self.alpha = torch.nn.Parameter(torch.tensor(1.0))
        self.beta = torch.nn.Parameter(torch.zeros(5))
        self.kappa = torch.nn.Parameter(torch.zeros(C))
        self.ridge = torch.nn.Parameter(torch.tensor(1.0))
        self.other = torch.nn.Parameter(torch.tensor(0.0))

    def centres(self, v: torch.Tensor) -> tuple:
        """([n, K, C] centres, [K] the class of each, [K] the candidate of each)."""
        n, k, _ = v.shape
        if self.kind in ("turn", "both"):
            s = v[..., 1:4][..., self.pi]                                  # [n, k, 24, 3]
            q = qmul(v[..., None, 4:], self.g)
            q = q * torch.where(q[..., :1] < 0, -1.0, 1.0)
            c = torch.cat([v[..., None, :1].expand(-1, -1, 24, -1), s, q], -1).reshape(n, k * 24, 8)
            return c, self.cls.repeat(k), torch.arange(k, device=v.device).repeat_interleave(24)
        return v, torch.zeros(k, dtype=torch.long, device=v.device), torch.arange(k, device=v.device)

    def forward(self, r: dict) -> torch.Tensor:
        """[n, C'] bits of the channels past block 0."""
        live = self.of > 0
        x, h, now = r["x"], r["h"], None
        total = torch.zeros(len(x), len(self.of), device=x.device)
        logit = torch.zeros_like(total)
        for b in range(1, len(self.before)):
            if int(self.group[b]) != now:                                  # the candidates of the block's channel group
                now = int(self.group[b])
                c, cls, cand = self.centres(r["v"][:, now].float())
                prior = self.alpha * r["lw"][:, now][:, cand] + self.beta[cls] - self.beta[0]
            pre, here = self.before[b] > 0, (self.of == b).nonzero()[:, 0]
            size, got = int(pre.sum()), c
            xp, cp, sp = x[:, None, pre], c[..., pre], self.sig[pre]
            if self.kind in ("factor", "factorhue"):
                w = 1 / sp ** 2
                if self.kind == "factorhue":                               # one factor per block's colour channel
                    w = w * torch.where(self.hue[pre] == self.hue[here[0]], 1.0, torch.sigmoid(self.other))
                a = ((xp * cp * w).sum(-1) + self.ridge.exp()) / ((cp * cp * w).sum(-1) + self.ridge.exp())
                a = a.clamp(0.25, 4)[..., None]
                got, cp = c * a, cp * a
            elif self.kind in ("norm", "both") and int(here[0]) == 6:      # the rotation's second block
                xr, cr = x[:, None, 4:6], c[..., 4:6]
                a = ((xr * cr).sum(-1) + self.ridge.exp() * 10) / ((cr * cr).sum(-1) + self.ridge.exp() * 10)
                got = c * a.clamp(0.25, 4)[..., None]
                cp = torch.cat([cp[..., :4], cp[..., 4:] * a.clamp(0.25, 4)[..., None]], -1)
            D = (((xp - cp) / sp) ** 2).clamp(max=CAP).sum(-1)
            u = torch.softmax(prior - 0.5 * torch.exp(self.t) * D, -1)
            s = h[:, here] * torch.exp(self.kappa[here])
            total[:, here] = (u[:, None] * bin_mass(x[:, here, None], got[..., here].transpose(1, 2), s[..., None])).sum(-1)
            logit[:, here] = (self.b0[here] + self.b[0] * torch.log1p(D.amin(-1, keepdim=True) / size) + self.b[1] * math.log(size))
        B = torch.sigmoid(logit[:, live])
        return -torch.log2(((1 - B) * r["p"][:, live] + B * total[:, live]).clamp_min(FLOOR))


def fitted(rows: dict, train: list, make, steps: int, device: str, batch: int = 256) -> Extra:
    model = make().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 1e-3)
    g = torch.Generator().manual_seed(0)
    for _ in range(steps):
        pick = torch.randperm(len(train), generator=g)[:4].tolist()
        parts = []
        for i in pick:
            r = rows[train[i]]
            at = torch.randint(len(r["x"]), (batch,), generator=g)
            parts.append({k: t[at] for k, t in r.items()})
        loss = model({k: torch.cat([p[k] for p in parts]).to(device) for k in parts[0]}).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    return model


def main() -> None:
    device, cap, rows_dir, state, out = sys.argv[1], float(sys.argv[2]), Path(sys.argv[3]), torch.load(sys.argv[4], weights_only=True, map_location="cpu"), Path(sys.argv[5])
    n_rows, steps, scenes = (int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((6, 2048), (7, 300), (8, 20)))
    streams = sys.argv[9].split(",") if len(sys.argv) > 9 else ["geo", "feq", "fea"]
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    marks = sorted(rows_dir.glob("seed0/dev/*.done"))[:scenes]
    ids, group, t0 = [m.stem for m in marks], tuple(t.to(device) for t in cube()), time.time()
    res = {"scenes": ids, "rows": n_rows, "steps": steps, "streams": {}, "constants": {}}
    for s in streams:
        reader = CombinedReader(s, "net", True, True, seed=STREAMS.index(s), past=True).to(device).eval()
        reader.load_state_dict(state["EPA"][s])
        reader.requires_grad_(False)
        rows, scale = {}, {}
        sig = []
        for m in marks:
            item = torch.load(m.parent / json.loads(m.read_text())["files"][0], weights_only=True, map_location="cpu", mmap=True)
            rows[m.stem] = scene_rows(reader, item, s, n_rows, device)
            with_memory = item[s]["x"].shape[0]
            scale[m.stem] = item[s]["part_rows"] / item[s]["drawn"] * with_memory / len(rows[m.stem]["x"])
            f = item[s]["f"]
            var = 0.5 * torch.log(torch.exp(2 * f["ls"][:1000].float()) + 1 / 12)
            sig.append(torch.exp((f["lw"][:1000].float().exp() * var).sum(-1)))
        sig = torch.cat(sig).median(0).values.to(device)
        order = reader.by_block
        live = (order.of > 0).cpu()
        got = {i: {"scale": scale[i], "rows": len(r["x"]), "fm": (-torch.log2(r["p_fm"])).double().sum(0).tolist(),
                   "epa": (-torch.log2(r["p"])).double().sum(0).tolist()} for i, r in rows.items()}
        print(f"{s}: rows ready, {time.time() - t0:.0f} s", flush=True)
        for kind in KINDS[s]:
            for half in (0, 1):
                model = fitted(rows, [i for k, i in enumerate(ids) if k % 2 != half], lambda: Extra(s, kind, order, sig, group), steps, device)
                res["constants"][f"{s}/{kind}/{half}"] = {k: v.tolist() for k, v in model.state_dict().items()}
                with torch.no_grad():
                    for i in ids[half::2]:
                        r, saved = rows[i], torch.zeros(len(order.of), dtype=torch.float64)
                        for a in range(0, len(r["x"]), 512):
                            part = {k: t[a: a + 512].to(device) for k, t in r.items()}
                            saved[live] += (-torch.log2(part["p"][:, live]) - model(part)).double().sum(0).cpu()
                        got[i][kind] = saved.tolist()
            res["streams"][s] = got
            json.dump(res, open(out, "w"))
            v = [100 * sum(g[kind]) / sum(g["fm"]) for g in got.values()]
            mean = sum(v) / len(v)
            se = (sum((a - mean) ** 2 for a in v) / max(len(v) - 1, 1) / len(v)) ** 0.5
            print(f"{s} {kind}: {mean:+.3f} +- {se:.3f} % of FM's bits less than EPA ({sum(a > 0 for a in v)}/{len(v)}), {time.time() - t0:.0f} s", flush=True)
    print(f"done, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
