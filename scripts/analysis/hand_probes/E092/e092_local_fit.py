"""e092_local_fit.py <cache dir> <stream> <kind> <near> <fit files> <epochs> [out.pt]: does a predictor over the 64 decoded neighbours tell the frozen head something it does not know? The head's
final mixture P is followed by (S) a shift and stretch of the symbol's normal scores and (M) one more component, both set by small numbers per channel and a small network from what
the predictor says against the head's mean and width (nothing of the symbol itself). Learnt on the first files, read on the others (other scenes), in points of FM's bits of the stream.
kinds: calib (the predictor says nothing: what recalibrating the head gives), average (a kernel average over place and the channels decoded before, learnt weights per channel), process (a
Gaussian process with the same covariance and a part linear in the decoded channels: exact regression on the 64 neighbours), place (the process without the decoded channels); global, mean, bayes (Bayes); wishart<reaches>[letters][~priors]
(Wishart: p the place in front, q the lengths, a weights by the lie, s the scene's own moments, c corrected copies, l likeness of the errors decoded before; ~8 a dictionary of eight priors
mixed by what is known of the row); :shuffled gives every row the neighbours of another row of its scene."""
import math, sys, time
from pathlib import Path
import torch
from torch import nn
from torch.nn.functional import softplus
sys.path.insert(1, "/workspace/3DGS-Compression/src")
torch.set_num_threads(3)
from gsclab.fcgs_refined_reader import between, KEEP
folder, stream, kind, NEARK, FIT, EPOCHS = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
torch.manual_seed(0)
files = sorted(folder.glob("*.pt"))
from gsclab.fcgs_error_memory import Columns
ORDER = torch.sort(Columns(stream).group, stable=True).indices                      # the coding order: group after group (feq: all red, all green, all blue)


LIE = any(k.startswith("wishart") and ("q" in k or "a" in k[7:]) for k in kind.split(":")[0].split("+"))        # (needs the lie of the positions: apart_cache.py)


def rows(p):
    d = torch.load(p, map_location="cpu", weights_only=True)[stream]
    d = {k: (v[..., ORDER] if torch.is_tensor(v) and k in ("x", "A", "h", "mean", "width", "low", "high", "bits", "fm_bits", "e", "lk") else v) for k, v in d.items()}
    off = d["offsets"].float()
    r = off.norm(dim=-1)
    order = r.argsort(-1)
    scale = r.gather(1, order[:, 15:16]).clamp_min(1e-9)
    order = order[:, :NEARK]
    off = off.gather(1, order[..., None].expand(-1, -1, 3)) / scale[..., None]
    more = {}
    lie = p.parent.with_name(p.parent.name + "_apart") / p.name
    if LIE:
        q_ = torch.load(lie, map_location="cpu", weights_only=True)[stream]
        assert torch.equal(q_["x"].float()[..., ORDER], d["x"].float()), p.name
        more = {"apart": q_["apart"].float().gather(1, order[..., None].expand(-1, -1, 10))}
    pick = order[..., None].expand(-1, -1, d["e"].shape[-1])
    t = (d["e"].float().gather(1, pick) * torch.exp(-d["lk"].float().gather(1, pick))).clamp(-5, 5)
    h = d["h"].clamp_min(0.05)
    y = ((d["x"].float() - d["A"]) / h).clamp(-5, 5)
    return {"off": off, "t": t, "y": y, "x": d["x"].float(), "A": d["A"], "h": h, "mean": d["mean"], "width": d["width"].clamp_min(0.05), "low": d["low"], "high": d["high"],
            "bits": d["bits"], "fm": d["fm_bits"], "gap": d["gap"].long(), **more}


data = [rows(p) for p in files]
SCENE_M = torch.stack([d["t"].reshape(-1, d["t"].shape[-1]).mean(0) for d in data])                       # [files, C]
SCENE_S = torch.stack([(lambda v: v.T @ v / len(v))(d["t"].reshape(-1, d["t"].shape[-1])) for d in data])       # [files, C, C]: second moments
for i_, d in enumerate(data):
    d["file"] = torch.full((len(d["x"]),), i_)
if kind.endswith(":shuffled"):
    kind = kind[:-9]
    for d in data:
        other = torch.randperm(len(d["x"]), generator=torch.Generator().manual_seed(3))
        for k_ in ("off", "t", "apart"):
            if k_ in d:
                d[k_] = d[k_][other]                           # (the scene stays the same)
fit = {k: torch.cat([d[k] for d in data[:FIT]]) for k in data[0]}
test = [d for d in data[FIT:]]
n, C = fit["x"].shape
print(f"{stream} {kind}, {NEARK} neighbours: {n} rows of {FIT} scenes to fit, {len(test)} other scenes", flush=True)


class Predictor(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.logl, self.lognoise = nn.Parameter(torch.full((C,), math.log(2.0))), nn.Parameter(torch.full((C,), math.log(0.5)))
        self.logc = nn.Parameter(torch.full((C,), -3.0))
        self.lin, self.rbf = nn.Parameter(torch.full((C, C), -3.0)), nn.Parameter(torch.full((C, C), -3.5))
        self.logamp = nn.Parameter(torch.zeros(C))
        self.register_buffer("before", torch.tril(torch.ones(C, C), -1))

    def forward(self, d):
        off, t, y = d["off"], d["t"], d["y"]
        D, r = torch.cdist(off, off), off.norm(dim=-1)
        l = self.logl.exp()[None, :, None, None]
        logK, logk = -D[:, None] / l, -r[:, None] / l[..., 0]
        lin = rb = None
        if self.kind != "place":
            tau, gam = (softplus(p) * self.before for p in (self.rbf, self.lin))
            P = torch.einsum("cb,nib,njb->ncij", tau, t, t)
            q = P.diagonal(dim1=-2, dim2=-1)
            qy = torch.einsum("cb,nb->nc", tau, y ** 2)
            Py = torch.einsum("cb,nib,nb->nci", tau, t, y)
            logK = logK - 0.5 * (q[..., None] + q[..., None, :] - 2 * P)
            logk = logk - 0.5 * (q + qy[..., None] - 2 * Py)
            G, g = torch.einsum("cb,nib,njb->ncij", gam, t, t), torch.einsum("cb,nib,nb->nci", gam, t, y)
            gy = torch.einsum("cb,nb->nc", gam, y ** 2)
        else:
            G = g = gy = 0.0
        target = t.transpose(1, 2)                                                  # [n, C, k]
        if self.kind == "average":
            w = torch.softmax(logk, -1)
            mean = (w * target).sum(-1)
            var = (w * (target - mean[..., None]) ** 2).sum(-1) + softplus(self.lognoise)
            return mean, 0.5 * torch.log(var) + self.logamp
        c0 = self.logc.exp()[None, :, None]
        K = logK.exp() * (1 + G) + c0[..., None]
        k = logk.exp() * (1 + g) + c0
        noise = self.lognoise.exp()
        K = K + torch.diag_embed(noise[None, :, None].expand(K.shape[0], C, K.shape[-1]))
        L = torch.linalg.cholesky(K)
        a = torch.linalg.solve_triangular(L, torch.stack([k, target], -1), upper=False)
        mean = (a[..., 0] * a[..., 1]).sum(-1)
        var = (1 + gy + c0[..., 0] - (a[..., 0] ** 2).sum(-1)).clamp_min(1e-4) + noise
        return mean, 0.5 * torch.log(var) + self.logamp


class Bayes(nn.Module):
    """Bayesian linear regression with a learnt prior, per row and channel: the 64 neighbours (weighted by place and by the likeness of the channels decoded before) are the data, a
    few learnt combinations of the errors decoded before the regressors. kinds: bayes (as said), global (the prior alone: the same slopes everywhere), mean (no regressors)."""

    def __init__(self, kind, p=8):
        super().__init__()
        self.kind = kind
        self.p = p
        t, y = fit["t"], fit["y"]
        both = torch.cat([y, t[:, ::8].reshape(-1, C)])[:60000]
        cov = both.T @ both / len(both)
        P, b0 = torch.zeros(C, p, C), torch.zeros(C, p)
        for c in range(1, C):                                                       # to begin with: the channels decoded before that tell the most, and their slopes
            some = min(p, c)
            left, chosen = cov.clone(), []
            for _ in range(some):                                                   # (greedy selection)
                best, gain = None, -1.0
                for b in range(c):
                    if b in chosen:
                        continue
                    idx = chosen + [b]
                    A = cov[idx][:, idx] + 1e-3 * torch.eye(len(idx))
                    got = float(cov[c, idx] @ torch.linalg.solve(A, cov[idx, c]))
                    if got > gain:
                        best, gain = b, got
                chosen.append(best)
                if c > 16 and len(chosen) >= 4:                                     # (enough of a start)
                    break
            idx = chosen
            slopes = torch.linalg.solve(cov[idx][:, idx] + 1e-3 * torch.eye(len(idx)), cov[idx, c])
            for i, b in enumerate(idx):
                P[c, i, b], b0[c, i] = 1.0, slopes[i]
        self.P, self.b0 = nn.Parameter(P + 0.01 * torch.randn(P.shape)), nn.Parameter(b0)
        self.a0 = nn.Parameter(torch.zeros(C))
        self.logprec = nn.Parameter(torch.full((C, p + 1), 1.0))
        self.logl, self.rbf = nn.Parameter(torch.full((C,), math.log(2.0))), nn.Parameter(torch.full((C, C), -3.5))
        self.lognu, self.logs0, self.logw = nn.Parameter(torch.full((C,), 1.0)), nn.Parameter(torch.zeros(C)), nn.Parameter(torch.zeros(C))
        self.logamp = nn.Parameter(torch.zeros(C))
        self.register_buffer("before", torch.tril(torch.ones(C, C), -1))

    def forward(self, d):
        off, t, y = d["off"], d["t"], d["y"]
        P = self.P * self.before[:, None]
        z, zr = torch.einsum("cpb,nkb->nckp", P, t), torch.einsum("cpb,nb->ncp", P, y)
        prior = lambda q: (q * self.b0[None, :, None] if q.dim() == 4 else q * self.b0[None]).sum(-1)
        base = prior(zr) + self.a0
        if self.kind == "global":
            return base, self.logamp.expand_as(base)
        r = t.transpose(1, 2) - prior(z) - self.a0[None, :, None]                   # [n, C, k]
        tau = softplus(self.rbf) * self.before
        far = torch.einsum("cb,nkb->nck", tau, t ** 2) + torch.einsum("cb,nb->nc", tau, y ** 2)[..., None] - 2 * torch.einsum("cb,nkb,nb->nck", tau, t, y)
        w = torch.exp(self.logw[None, :, None] - off.norm(dim=-1)[:, None] / self.logl.exp()[None, :, None] - 0.5 * far)
        one = torch.ones_like(r)[..., None]
        phi, phir = (torch.cat([one, z], -1), torch.cat([torch.ones_like(base)[..., None], zr], -1)) if self.kind.startswith("bayes") else (one, torch.ones_like(base)[..., None])
        wphi = w[..., None] * phi
        A = phi.transpose(-1, -2) @ wphi + torch.diag_embed(self.logprec[:, : phi.shape[-1]].exp())
        L = torch.linalg.cholesky(A)
        rhs = torch.cat([(wphi * r[..., None]).sum(2)[..., None], phir[..., None]], -1)
        sol = torch.cholesky_solve(rhs, L)
        beta, back = sol[..., 0], sol[..., 1]
        mean = base + (phir * beta).sum(-1)
        rest = r - (phi * beta[:, :, None]).sum(-1)
        nu = self.lognu.exp()
        s2 = (nu * (2 * self.logs0).exp() + (w * rest ** 2).sum(-1)) / (nu + w.sum(-1))
        return mean, 0.5 * torch.log(s2 * (1 + (phir * back).sum(-1))) + self.logamp


class Wishart(nn.Module):
    """The row's errors as one draw from the neighbourhood's Gaussian, whose mean and covariance have a normal-inverse-Wishart prior (learnt: the scene-independent mean and
    covariance and what they weigh in neighbours) and the weighted 64 neighbours as data. One Cholesky factor of a C x C matrix gives every channel's regression on all channels
    before it. H weightings (lengths), one prediction each. p: the neighbour's place stands in front of its errors (the row's own is 0): the mean may slope in space. l: per channel
    group a factor of its own, whose weights know how the neighbour's errors in the groups before resemble the row's."""

    def __init__(self, H, place=False, like=False, scene=False, copies=False, lengths=False, by_apart=False, atoms=0):
        super().__init__()
        self.atoms = atoms
        self.lengths, self.by_apart = lengths, by_apart
        self.lin_apart = nn.Parameter(torch.zeros(H, 16))
        self.H, self.place, self.like, self.scene, self.copies = H, place, like, scene, copies
        self.logscene = nn.Parameter(torch.full((H,), 1.0))
        self.logtau, self.logrho = nn.Parameter(torch.full((H, C), -2.5)), nn.Parameter(torch.full((H, C), -0.5))
        self.D = D = C + 3 * place + 6 * lengths
        t = fit["t"][:, ::8].reshape(-1, C)[:60000]
        cov = t.T @ t / len(t) + 0.02 * torch.eye(C)
        L0 = torch.eye(D)
        L0[-C:, -C:] = torch.linalg.cholesky(cov)
        self.L0 = nn.Parameter(L0[None].repeat(H, 1, 1))
        self.m0 = nn.Parameter(torch.zeros(H, D))
        self.lognu, self.logkappa = nn.Parameter(torch.full((H,), 2.0)), nn.Parameter(torch.full((H,), 0.0))
        self.logl = nn.Parameter(torch.tensor([1.0 * 3 ** i for i in range(H)]).log())
        self.power, self.logw = nn.Parameter(torch.full((H,), 0.5)), nn.Parameter(torch.zeros(H))
        self.logamp = nn.Parameter(torch.zeros(H, C))
        if atoms:                                                                    # a dictionary of priors, mixed by what is known of the row before its first symbol
            self.L0 = nn.Parameter(L0[None, None].repeat(H, atoms, 1, 1) + 0.05 * torch.randn(H, atoms, D, D))
            self.m0 = nn.Parameter(0.05 * torch.randn(H, atoms, D))
            self.pick_net = nn.Sequential(nn.Linear(4 * C, 48), nn.GELU(), nn.Linear(48, H * atoms))
            some = {k: v[:20000] for k, v in fit.items()}
            c_ = self.context(some)
            self.register_buffer("c_mean", c_.mean(0)), self.register_buffer("c_std", c_.std(0).clamp_min(1e-3))
        self.group = Columns(stream).group[ORDER].tolist()
        self.tau = nn.Parameter(torch.full((H, max(self.group) + 1, C), -4.0))

    @staticmethod
    def context(d):
        return torch.cat([torch.log(d["h"]), (d["A"] / d["h"]).clamp(-5, 5), d["t"].mean(1), torch.log((d["t"] ** 2).mean(1) + 0.05)], -1)

    def forward(self, d):
        off, t, y = d["off"], d["t"], d["y"]
        if self.place:
            t, y = torch.cat([off.clamp(-6, 6), t], -1), torch.cat([torch.zeros(len(y), 3), y], -1)
        if self.lengths:                                                             # (the row's lengths less the neighbour's: row files' `apart`)
            t, y = torch.cat([-d["apart"][..., :6], t], -1), torch.cat([torch.zeros(len(y), 6), y], -1)
        n, D = len(t), self.D
        r = off.norm(dim=-1)[:, None]
        logw = self.logw[None, :, None] - r / self.logl.exp()[None, :, None] - self.power[None, :, None] * torch.log(r.clamp_min(0.1))                # [n, H, k]
        if self.by_apart:
            a_ = d["apart"]
            logw = logw + (torch.cat([-0.5 * a_[..., :6] ** 2, -a_[..., :6].abs(), a_[..., 6:]], -1) @ self.lin_apart.T).transpose(1, 2)
        kappa, nu = self.logkappa.exp(), self.lognu.exp()
        L0 = torch.tril(self.L0)
        prior, m0 = (L0 @ L0.transpose(-1, -2))[None], self.m0[None]
        if self.atoms:
            pi = torch.softmax(self.pick_net((self.context(d) - self.c_mean) / self.c_std).view(n, self.H, self.atoms), -1)
            self.pi = pi
            m0 = torch.einsum("nhk,hkc->nhc", pi, self.m0)
            prior = torch.einsum("nhk,hkcd->nhcd", pi, prior[0] + self.m0[..., None] * self.m0[..., None, :]) - m0[..., None] * m0[..., None, :]            # (the mixture's covariance)
        out = []
        for g in sorted(set(self.group)) if self.like else [None]:
            lw = logw
            if g is not None:
                seen = torch.tensor([float(v < g) for v in self.group])
                tau = softplus(self.tau[:, g]) * seen                                # [H, C]
                diff = (d["t"] - d["y"][:, None]) ** 2                               # [n, k, C]
                lw = lw - 0.5 * torch.einsum("hc,nkc->nhk", tau, diff)
            w = torch.exp(lw)
            total = w.sum(-1)
            first, extra = torch.einsum("nhk,nkc->nhc", w, t), 0.0
            if self.scene:                                                           # the scene's own rows as so many more neighbours
                a = self.logscene.exp()
                total = total + a
                first = first + a[None, :, None] * SCENE_M[d["file"]][:, None]
                extra = a[None, :, None, None] * SCENE_S[d["file"]][:, None]
            mean = (first + kappa[None, :, None] * m0) / (total + kappa)[..., None]
            wt = torch.exp(0.5 * lw)[..., None] * t[:, None]                         # [n, H, k, D] (no root of a weight that is 0)
            S = wt.transpose(-1, -2) @ wt + extra - (total + kappa)[..., None, None] * mean[..., None] * mean[..., None, :] + kappa[None, :, None, None] * m0[..., None] * m0[..., None, :]
            P = nu[None, :, None, None] * (prior + 1e-3 * torch.eye(D)) + 0.5 * (S + S.transpose(-1, -2))
            L = torch.linalg.cholesky(P)
            q = torch.linalg.solve_triangular(L, (y[:, None] - mean)[..., None], upper=False)[..., 0]
            diag = L.diagonal(dim1=-2, dim2=-1)
            at = mean + ((L - torch.diag_embed(diag)) @ q[..., None])[..., 0]        # (only the channels before)
            size = q ** 2
            before = torch.cumsum(size, -1) - size
            k = torch.arange(D, dtype=torch.float32)
            ls = torch.log(diag) + 0.5 * torch.log((1 + before) / (nu[None, :, None] + total[..., None] + k)) + 0.5 * torch.log(1 + 1 / (total + kappa))[..., None]
            out.append((at[..., -C:], ls[..., -C:]))
            if self.copies:                                                          # every neighbour's own residual of the regression, put on the row's prediction
                Q = torch.linalg.solve_triangular(L, (t[:, None] - mean[:, :, None]).transpose(-1, -2), upper=False)                       # [n, H, D, k]
                far = (Q - q[..., None]) ** 2 * self.logtau.exp()[None, :, :, None]
                far = torch.cumsum(far, 2) - far
                W = torch.log_softmax(lw[:, :, None] - 0.5 * far, -1)
                self.kernel = at[..., None] + diag[..., None] * Q, W, ls + self.logrho                                                       # centres, log weights, log width
        if self.like:
            pick = torch.tensor(self.group)[None, None, :, None].expand(n, self.H, C, 1)
            at, ls = (torch.stack([o[i] for o in out], -1).gather(-1, pick)[..., 0] for i in (0, 1))
        else:
            at, ls = out[0]
        return at, ls + self.logamp


def predictors() -> list:
    """The kinds joined by a + (each a module that gives (mean, log width) [n, C] or [n, H, C])."""
    out = []
    for k in kind.split("+"):
        if k.startswith("wishart"):
            k, _, atoms = k.partition("~")
            out.append(Wishart(int(k[7:].strip("plscqa") or 1), "p" in k[7:], "l" in k[7:], "s" in k[7:], "c" in k[7:], "q" in k[7:], "a" in k[7:], int(atoms or 0)))
        elif k in ("global", "mean") or k.startswith("bayes"):
            out.append(Bayes(k, int(k[5:] or 8) if k.startswith("bayes") else 8))
        elif k != "calib":
            out.append(Predictor(k))
    return out


class After(nn.Module):
    def __init__(self):
        super().__init__()
        self.preds = nn.ModuleList(predictors())
        self.H = sum(getattr(p, "H", 1) for p in self.preds)
        self.K = sum(p.H for p in self.preds if getattr(p, "copies", False))
        F, O = 2 + 4 * self.H, 2 + 2 * (self.H + self.K)
        self.emb = nn.Parameter(0.1 * torch.randn(C, 8))
        self.lin = nn.Parameter(torch.zeros(C, O, F))
        self.net = nn.Sequential(nn.Linear(F + 8, 48), nn.GELU(), nn.Linear(48, O))
        nn.init.zeros_(self.net[-1].weight), nn.init.zeros_(self.net[-1].bias)
        self.bias = nn.Parameter(torch.tensor([0.0, 0.0] + [-4.0, 0.0] * (self.H + self.K)).repeat(C, 1))

    def forward(self, d):
        ratio = torch.log(d["width"] / d["h"])
        f, comps = [torch.ones_like(ratio), ratio.clamp(-3, 3)], []
        for p in self.preds:
            m, ls = p(d)
            for m_, ls_ in ([(m, ls)] if m.dim() == 2 else zip(m.unbind(1), ls.unbind(1))):
                at = d["A"] + d["h"] * m_                                           # the predictor's mean and width, in steps
                u, v = ((at - d["mean"]) / d["width"]).clamp(-4, 4), torch.log(d["h"]) + ls_ - torch.log(d["width"])
                f += [u, v.clamp(-3, 3), u * torch.exp(-v.clamp(-2, 2)), u.abs()]
                comps.append((at, torch.log(d["h"]) + ls_))
        f = torch.stack(f, -1)
        o = torch.einsum("cof,ncf->nco", self.lin, f) + self.net(torch.cat([f, self.emb.expand(len(f), -1, -1)], -1)) + self.bias
        shift, stretch = o[..., 0].clamp(-3, 3), torch.exp(o[..., 1].clamp(-2, 2))
        p = (1 - KEEP) * between((d["low"] - shift) / stretch, (d["high"] - shift) / stretch) + KEEP * 2.0 ** -d["bits"]
        if comps:                                                                   # one more component at every predictor's place
            share = torch.softmax(torch.cat([torch.zeros_like(o[..., :1]), o[..., 2::2]], -1), -1)
            p = share[..., 0] * p
            for i, (at, ls_) in enumerate(comps):
                s = torch.exp(ls_ + o[..., 3 + 2 * i].clamp(-2, 2)).clamp_min(0.05)
                p = p + share[..., 1 + i] * between((d["x"] - 0.5 - at) / s, (d["x"] + 0.5 - at) / s)
            i = len(comps)
            for pred in self.preds:
                if getattr(pred, "copies", False):
                    centres, W, ls_ = pred.kernel
                    for h_ in range(pred.H):
                        at = d["A"][..., None] + d["h"][..., None] * centres[:, h_]  # [n, C, k]
                        s = torch.exp(torch.log(d["h"]) + ls_[:, h_] + o[..., 3 + 2 * i].clamp(-2, 2)).clamp_min(0.05)[..., None]
                        p = p + share[..., 1 + i] * (W[:, h_].exp() * between((d["x"][..., None] - 0.5 - at) / s, (d["x"][..., None] + 0.5 - at) / s)).sum(-1)
                        i += 1
        return -torch.log2(p.clamp_min(1e-9))


m = After()
opt = torch.optim.Adam([{"params": [p for k, p in m.named_parameters() if not k.startswith("net")], "lr": 1e-2}, {"params": m.net.parameters(), "lr": 2e-3}])
B, t0 = 256 if stream != "feq" else 128, time.time()
steps = EPOCHS * (n // B)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * i / steps)))


def look(tag):
    out, per = [], []
    with torch.no_grad():
        for d in test:
            new = torch.cat([m({k: v[i:i + 125] for k, v in d.items()}) for i in range(0, len(d["x"]), 125)])
            out.append(100 * float((d["bits"] - new).sum() / d["fm"].sum()))
            per.append((d["bits"] - new).mean(0))
    o = torch.tensor(out)
    print(f"{tag}: the head {100 * sum(float((d['fm'] - d['bits']).sum()) for d in test) / sum(float(d['fm'].sum()) for d in test):.2f} fewer than FM; now {o.mean():+.3f} ± "
          f"{o.std() / len(o) ** 0.5:.3f} more ({int((o > 0).sum())}/{len(o)} scenes), {time.time() - t0:.0f} s; bits a symbol by channel " + " ".join(f"{v:+.3f}" for v in torch.stack(per).mean(0).tolist()[:: max(1, C // 12)]), flush=True)
    return o


look("start")
g = torch.Generator().manual_seed(1)
i, run = 0, 0.0
for ep in range(EPOCHS):
    for idx in torch.randperm(n, generator=g)[: n // B * B].view(-1, B):
        d = {k: v[idx] for k, v in fit.items()}
        loss = m(d).sum() / B
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0)
        opt.step(), sched.step()
        i += 1
    o = look(f"epoch {ep + 1}")
if len(sys.argv) > 7:
    torch.save({"state": m.state_dict(), "points": o}, sys.argv[7])
for p in m.preds:
    if isinstance(p, Wishart) and p.atoms:
        with torch.no_grad():
            p({k: v[:2000] for k, v in fit.items()})
            e_ = -(p.pi * torch.log(p.pi + 1e-9)).sum(-1).mean(0)
            print("atoms: each row's mixture has the entropy of", [round(float(torch.exp(v)), 2) for v in e_], "atoms; shares", [[round(float(v), 2) for v in r] for r in p.pi.mean(0)])
    if isinstance(p, Wishart):
        print("lengths", [round(float(v), 2) for v in p.logl.exp()], "powers", [round(float(v), 2) for v in p.power], "the prior weighs", [round(float(v), 1) for v in p.lognu.exp()],
              "neighbours, a neighbour at the 16th's distance", [round(float(torch.exp(a - 1 / b.exp())), 2) for a, b in zip(p.logw, p.logl)],
              *(["the scene", [round(float(v), 2) for v in p.logscene.exp()]] if p.scene else []), *(["tau", [round(float(v), 3) for v in p.logtau.exp().mean(1)], "rho", [round(float(v), 2) for v in p.logrho.exp().mean(1)]] if p.copies else []))
