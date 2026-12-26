"""Usage as e092_closed_form.py (exploration of 2026-12-26, E091's note; it made the code LONGER). That script's pass with another learner in closed form: the head's LAST LAYER, for each channel its own
correction theta [D, O] of the outputs o (the widths, shifts and shares of the mixture), o' = o + phi theta, phi = (1, FM's representation, the head's last hidden layer), whitened.
Around the still head the code length is quadratic with the curvature A (x) F (K-FAC, Martens & Grosse 2015; the last layer's Laplace approximation): A = sum phi phi', F = mean g g', g = the
gradient of the row's nats in o at the still head. So theta = -(A + lam I)^-1 (sum phi g') (F + mu diag F)^-1 on all rows decoded before: no step size, no pass back through the network.
NAMES: "<deep|both> <lam> <mu> [scale]"."""
import math, os, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("NAMES", "still,deep 1e4 0.1,both 1e4 0.1,both 3e4 0.1,both 3e4 0.01,both 1e5 0.1")
import e092_closed_form as W
from gsclab import fcgs_error_train as ET
from gsclab.fcgs_error_memory import STREAMS, mixture_bits, unpack

LIMIT, N0 = 1.5, 2000.0


class Last(W.Closed):
    def __init__(self, stream, reader, files):
        for p in reader.parameters():
            p.requires_grad_(False)
        self.passes, self.calls, self.delta, self.outs = 2 if reader.updates else 1, 0, None, reader.net[-1].out_features
        super().__init__(stream, reader, files)
        reader.net[-1].register_forward_hook(self._hook)
        self.F0 = self._fisher(files)

    def _hook(self, m, i, o):
        self.calls += 1
        if self.calls == self.passes and self.delta is not None:
            return o + self.delta
        return o

    def _bits(self, f, x, delta):
        self.calls, self.delta = 0, delta
        got = mixture_bits(x, *self.reader(f, x))
        self.calls, self.delta = 0, None
        return got

    def _grads(self, f, x):
        """The still head's bits [n, C], the gradient of the nats in its last layer's outputs [n, C, O], and the features' raw numbers."""
        with torch.enable_grad():
            delta = torch.zeros(len(x), self.C, self.outs, device="cuda", requires_grad=True)
            bits = self._bits(f, x, delta)
            g, = torch.autograd.grad(bits.sum(), delta)
        return bits.detach(), (g * math.log(2.0)).clamp(-8, 8), f["y"].float(), self.last.float()

    def _fisher(self, files):
        out, n = 0.0, 0
        for p in files:
            rows = ET.loaded(p)[self.stream]
            f, x = unpack({k: v[:2048] for k, v in rows["f"].items()}, "cuda"), rows["x"][:2048].cuda().float()
            for i in range(0, 2048, W.CHUNK[self.stream]):
                g = self._grads({k: v[i: i + W.CHUNK[self.stream]] for k, v in f.items()}, x[i: i + W.CHUNK[self.stream]])[1].transpose(0, 1)
                out, n = out + g.transpose(1, 2) @ g, n + g.shape[1]
        return out / n

    def begin(self):
        dims = {"y": 1 + self.basis[0][1].shape[-1], "deep": 1 + self.basis[1][1].shape[-1]}
        dims["both"] = dims["y"] + dims["deep"] - 1
        dims = {k: v for k, v in dims.items() if any(n.split(" ")[0] == k for n in self.names)}
        self.A = {k: torch.zeros(self.C, d, d, device="cuda") for k, d in dims.items()}
        self.R = {k: torch.zeros(self.C, d, self.outs, device="cuda") for k, d in dims.items()}
        self.S, self.seen = torch.zeros(self.C, self.outs, self.outs, device="cuda"), 0
        if self.given is None:                                           # tensors that never move
            self.beta = {k: torch.zeros(self.C, dims[k.split(" ")[0]], self.outs, device="cuda") for k in self.names[1:]}
            self.new = {k: (torch.zeros_like(self.A[k]), torch.zeros_like(self.R[k])) for k in self.A}
            self.newS, self.sums = torch.zeros_like(self.S), {k: torch.zeros((), dtype=torch.float64, device="cuda") for k in self.names}
        for b in self.beta.values():
            b.zero_()

    def _work(self):
        f, x, m = {k: v for k, v in self.given.items() if not k.startswith("_")}, self.given["_x"], self.given["_counted"][:, None]
        bits, g, y, deep = self._grads(f, x)
        with torch.no_grad():
            phi, g = self._features(y, deep), g * m[..., None]
            self.sums["still"] += (bits * m).double().sum()
            for name in self.names[1:]:
                delta = torch.einsum("ncd,cdo->nco", phi[name.split(" ")[0]], self.beta[name]).clamp(-LIMIT, LIMIT)
                self.sums[name] += (self._bits(f, x, delta) * m).double().sum()
            gt = g.transpose(0, 1)
            for k in self.new:
                w = (phi[k] * m[..., None]).transpose(0, 1)
                self.new[k][0].add_(w.transpose(1, 2) @ w)
                self.new[k][1].add_(w.transpose(1, 2) @ gt)
            self.newS.add_(gt.transpose(1, 2) @ gt)

    def _solve(self):
        F = (self.S + N0 * self.F0) / (self.seen + N0)
        d = F.diagonal(dim1=1, dim2=2)
        solved = {}
        for name in self.beta:
            kind, lam, mu, *scale = name.split(" ")
            if (kind, lam) not in solved:
                D = self.A[kind].shape[-1]
                prior = float(lam) * torch.cat([torch.full((1,), 0.01, device="cuda"), torch.ones(D - 1, device="cuda")])
                L, _ = torch.linalg.cholesky_ex(self.A[kind] + torch.diag(prior))
                solved[kind, lam] = torch.cholesky_solve(self.R[kind], L)                             # [C, D, O]
            damped = F + torch.diag_embed(float(mu) * d + 1e-4)
            L, _ = torch.linalg.cholesky_ex(damped)
            got = torch.cholesky_solve(solved[kind, lam].transpose(1, 2), L).transpose(1, 2)
            self.beta[name].copy_(-(float(scale[0]) if scale else 1.0) * got)


if __name__ == "__main__":
    W.Closed = Last
    W.main()
