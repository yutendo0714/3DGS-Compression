"""e092_local_wide_fit.py <stream> <kind> <fit files> <epochs> [test files]: e092_local_fit.py's local regression (two weightings, the place and the lengths in front) with the moments of a wider neighbourhood
(scripts/analysis/hand_probes/E092/e092_wide_stats.py). kinds: near (the 64 nearest rows), +r<k> (also the rings up to the k nearest, weighed by the same kernel at the ring's mean
distance times a learnt factor), +c1 / +c8 (also the decoded rows of the row's run of 1,024 / 8,192 rows in Morton order), +hue (geo: twelve numbers of the decoded colour in front)."""
import math, os, sys, time
from pathlib import Path
import torch
from torch import nn
sys.path.insert(1, "/workspace/3DGS-Compression/src")
torch.set_num_threads(3)
from gsclab.fcgs_error_memory import Columns
from gsclab.fcgs_refined_reader import between, KEEP
here = Path(os.environ["LOCAL_CACHE"])                                               # e092_local_cache.py's <out dir>
stream, kind, FIT, EPOCHS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
TEST = int(sys.argv[5]) if len(sys.argv) > 5 else 12
torch.manual_seed(0)
wide = Path("/workspace/3DGS-Compression/outputs/E092/_wide")
names = sorted(p.name for p in wide.glob("*.pt"))
assert len(names) >= FIT + 4, len(names)
names = names[:FIT] + names[FIT:][:TEST]
ORDER = torch.sort(Columns(stream).group, stable=True).indices
C, parts = len(ORDER), kind.split("+")
EDGES = [64, 128, 256, 512, 1024, 2048, 4096]
upto = next((int(p[1:]) for p in parts if p[0] == "r" and p[1:].isdigit()), 64)
RINGS = [1 + i for i, e in enumerate(EDGES[1:]) if e <= upto]                       # (0 is the ring of the 64 nearest, which stand there themselves)
CELLS = [7 + i for i, c in enumerate(("c1", "c8")) if c in parts]
# kind "near+m<k>": the rings from 65 to k as one
MERGED = next((int(p[1:]) for p in parts if p[0] == "m" and p[1:].isdigit()), 0)
if MERGED:
    RINGS = [1]
USE = RINGS + CELLS
HUE = "hue" in parts


def rows(name):
    w, d = (torch.load(f, map_location="cpu", weights_only=True)[stream] for f in (wide / name, here / name))
    F0 = w["front"]
    cols = torch.cat([torch.arange(F0) if HUE or stream != "geo" else torch.arange(6), F0 + ORDER])
    h = d["h"].clamp_min(0.05)[:, ORDER]
    x, A = d["x"].float()[:, ORDER], d["A"][:, ORDER]
    out = {"near": torch.cat([w["away"].float().clamp(-6, 6), w["near"].float()[..., cols]], -1), "r": w["away"].float().norm(dim=-1).clamp_max(1e3),
           "x": x, "A": A, "h": h, "y": ((x - A) / h).clamp(-5, 5), "mean": d["mean"][:, ORDER], "width": d["width"].clamp_min(0.05)[:, ORDER], "low": d["low"][:, ORDER], "high": d["high"][:, ORDER],
           "bits": d["bits"][:, ORDER], "fm": d["fm_bits"][:, ORDER]}
    if USE:
        out.update(count=w["count"][:, USE], first=w["mean"][:, USE][..., cols].clone(), second=w["second"][:, USE][..., cols, :][..., cols].clone(),
                   ring_r=torch.cat([w["r"], torch.zeros(len(x), 2)], 1)[:, USE])
        if MERGED:
            rings = [1 + i for i, e in enumerate(EDGES[1:]) if e <= MERGED]
            c = w["count"][:, rings].float()
            total = c.sum(1, keepdim=True)
            share = c / total.clamp_min(1)
            first = torch.einsum("nr,nrc->nc", share, w["mean"][:, rings][..., cols].float())
            second = torch.einsum("nr,nrcd->ncd", share, w["second"][:, rings][..., cols, :][..., cols].float())
            out.update(count=total, first=first[:, None], second=(second - first[:, :, None] * first[:, None]).half()[:, None], ring_r=(share * w["r"][:, rings].float()).sum(1, keepdim=True))
    return out


t0 = time.time()
data = [rows(n) for n in names]
fit = {k: torch.cat([d[k] for d in data[:FIT]]) for k in data[0]}
test = data[FIT:]
D = fit["near"].shape[-1]
F = D - C
n = len(fit["x"])
print(f"{stream} {kind}: {n} rows of {FIT} scenes to fit, {len(test)} other scenes, {F} columns in front, read in {time.time() - t0:.0f} s", flush=True)


class Local(nn.Module):
    def __init__(self, H=2):
        super().__init__()
        self.H = H
        t = fit["near"][:, ::8].reshape(-1, D)[:60000]
        t = t - t.mean(0)
        self.L0 = nn.Parameter(torch.linalg.cholesky(t.T @ t / len(t) + 0.02 * torch.eye(D))[None].repeat(H, 1, 1))
        self.m0 = nn.Parameter(torch.zeros(H, D))
        self.lognu, self.logkappa = nn.Parameter(torch.full((H,), 2.0)), nn.Parameter(torch.zeros(H))
        self.logl = nn.Parameter(torch.tensor([3.0 ** i for i in range(H)]).log())
        self.power, self.logw = nn.Parameter(torch.full((H,), 0.5)), nn.Parameter(torch.zeros(H))
        self.logamp = nn.Parameter(torch.zeros(H, C))
        self.more = nn.Parameter(torch.tensor([0.0 if u < 7 else -4.0 for u in USE]).repeat(H, 1))

    def kernel(self, r):
        return (self.logw[None, :, None] - r[:, None] / self.logl.exp()[None, :, None] - self.power[None, :, None] * torch.log(r[:, None].clamp_min(0.1))).clamp(-20, 3)

    def forward(self, d):
        t, kappa, nu = d["near"], self.logkappa.exp(), self.lognu.exp()
        lw = self.kernel(d["r"])                                                    # [n, H, 64]
        w = lw.exp()
        total, first = w.sum(-1), torch.einsum("nhk,nkc->nhc", w, t)
        if USE:                                                                     # weights a row of the ring or the cell [n, H, U]
            ring = torch.tensor([float(u < 7) for u in USE])
            a = torch.exp(self.kernel(d["ring_r"].clamp_min(0.1)) * ring + self.more[None]) * d["count"][:, None]
            total = total + a.sum(-1)
            m_r = nn.functional.pad(d["first"].float(), (3, 0))                     # [n, U, D] (the place: 0 on average)
            first = first + torch.einsum("nhu,nuc->nhc", a, m_r)
        mean = (first + kappa[None, :, None] * self.m0) / (total + kappa)[..., None]
        wt = torch.exp(0.5 * lw)[..., None] * (t[:, None] - mean[:, :, None])
        off = self.m0 - mean
        L0 = torch.tril(self.L0)
        P = nu[None, :, None, None] * (L0 @ L0.transpose(-1, -2))[None] + 1e-3 * (nu + total)[..., None, None] * torch.eye(D) + wt.transpose(-1, -2) @ wt + kappa[None, :, None, None] * off[..., None] * off[..., None, :]
        if USE:
            cov = d["second"].float() if MERGED else d["second"].float() - d["first"].float()[..., None] * d["first"].float()[..., None, :]                                              # [n, U, D-3, D-3]
            cov = nn.functional.pad(cov, (3, 0, 3, 0))
            place = torch.zeros(D)
            place[:3] = 1.0
            cov = cov + torch.diag(place)[None, None] * (d["ring_r"].clamp_min(1.0) ** 2 / 3)[..., None, None]
            out = torch.einsum("nhu,nucd->nhcd", a, cov)
            o = m_r[:, None] - mean[:, :, None]                                     # [n, H, U, D]
            P = P + out + torch.einsum("nhu,nhuc,nhud->nhcd", a, o, o)
        L = torch.linalg.cholesky(0.5 * (P + P.transpose(-1, -2)))
        y = torch.cat([torch.zeros(len(t), F), d["y"]], -1)
        q = torch.linalg.solve_triangular(L, (y[:, None] - mean)[..., None], upper=False)[..., 0]
        diag = L.diagonal(dim1=-2, dim2=-1)
        at = mean + ((L - torch.diag_embed(diag)) @ q[..., None])[..., 0]
        size = q ** 2
        before = torch.cumsum(size, -1) - size
        ls = torch.log(diag) + 0.5 * torch.log((1 + before) / (nu[None, :, None] + total[..., None] + torch.arange(D, dtype=torch.float32))) + 0.5 * torch.log(1 + 1 / (total + kappa))[..., None]
        return at[..., -C:], ls[..., -C:] + self.logamp


class After(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = Local()
        H = self.p.H
        Fi, O = 2 + 4 * H, 2 + 2 * H
        self.emb = nn.Parameter(0.1 * torch.randn(C, 8))
        self.lin = nn.Parameter(torch.zeros(C, O, Fi))
        self.net = nn.Sequential(nn.Linear(Fi + 8, 48), nn.GELU(), nn.Linear(48, O))
        nn.init.zeros_(self.net[-1].weight), nn.init.zeros_(self.net[-1].bias)
        self.bias = nn.Parameter(torch.tensor([0.0, 0.0] + [-4.0, 0.0] * H).repeat(C, 1))

    def forward(self, d):
        ratio = torch.log(d["width"] / d["h"])
        f, comps = [torch.ones_like(ratio), ratio.clamp(-3, 3)], []
        m, ls = self.p(d)
        for m_, ls_ in zip(m.unbind(1), ls.unbind(1)):
            at = d["A"] + d["h"] * m_
            u, v = ((at - d["mean"]) / d["width"]).clamp(-4, 4), torch.log(d["h"]) + ls_ - torch.log(d["width"])
            f += [u, v.clamp(-3, 3), u * torch.exp(-v.clamp(-2, 2)), u.abs()]
            comps.append((at, torch.log(d["h"]) + ls_))
        f = torch.stack(f, -1)
        o = torch.einsum("cof,ncf->nco", self.lin, f) + self.net(torch.cat([f, self.emb.expand(len(f), -1, -1)], -1)) + self.bias
        shift, stretch = o[..., 0].clamp(-3, 3), torch.exp(o[..., 1].clamp(-2, 2))
        p = (1 - KEEP) * between((d["low"] - shift) / stretch, (d["high"] - shift) / stretch) + KEEP * 2.0 ** -d["bits"]
        share = torch.softmax(torch.cat([torch.zeros_like(o[..., :1]), o[..., 2::2]], -1), -1)
        p = share[..., 0] * p
        for i, (at, ls_) in enumerate(comps):
            s = torch.exp(ls_ + o[..., 3 + 2 * i].clamp(-2, 2)).clamp_min(0.05)
            p = p + share[..., 1 + i] * between((d["x"] - 0.5 - at) / s, (d["x"] + 0.5 - at) / s)
        return -torch.log2(p.clamp_min(1e-9))


m = After()
opt = torch.optim.Adam([{"params": [p for k, p in m.named_parameters() if not k.startswith("net")], "lr": 1e-2}, {"params": m.net.parameters(), "lr": 2e-3}])
B = 128
steps = EPOCHS * (n // B)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * i / steps)))


def look(tag):
    out = []
    with torch.no_grad():
        for d in test:
            new = torch.cat([m({k: v[i:i + 125] for k, v in d.items()}) for i in range(0, len(d["x"]), 125)])
            out.append(100 * float((d["bits"] - new).sum() / d["fm"].sum()))
    o = torch.tensor(out)
    print(f"{tag}: now {o.mean():+.3f} ± {o.std() / len(o) ** 0.5:.3f} more ({int((o > 0).sum())}/{len(o)} scenes), {time.time() - t0:.0f} s; " + " ".join(f"{v:+.2f}" for v in out), flush=True)
    return o


g = torch.Generator().manual_seed(1)
for ep in range(EPOCHS):
    for idx in torch.randperm(n, generator=g)[: n // B * B].view(-1, B):
        d = {k: v[idx] for k, v in fit.items()}
        loss = m(d).sum() / B
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0)
        opt.step(), sched.step()
    o = look(f"epoch {ep + 1}")
p = m.p
print("lengths", [round(float(v), 2) for v in p.logl.exp()], "powers", [round(float(v), 2) for v in p.power], "prior", [round(float(v), 1) for v in p.lognu.exp()], "weight", [round(float(v), 2) for v in p.logw.exp()],
      "factors of the rings and cells", [[round(float(v), 2) for v in r] for r in p.more.exp()])
