"""How much of a decoded colour's error can the decoder take back? (E103, a look before its note.) A small network reads a row as it was decoded, and those of its nearest Gaussians, and gives a
correction of its 48 colour coefficients; it is taught on the rows of e103_rows.py to give back what the coding took. For the rows that were quantised as they are (feq) the correction stays inside
the step: the value cannot lie elsewhere. Read on dev's rows: the share of the squared error that is gone, by path and by degree.

    e103_fit.py <rows folder> <out.json> <lambda> <own|near> <steps> [<width> [<seed> [<weights folder>]]]        needs 4 GB of the card

With the weights of e103_weights.py an error counts as much as it does in the pictures, in the learning and in what is read; the rows of e103_rows_seen.py carry theirs (and were drawn by them).
"""
import json
import os
import sys
import time
from pathlib import Path

import torch
from torch import nn

if os.environ.get("GSCLAB_GPU_FRACTION"):
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
D, DEGREES = "cuda", ((0, 3), (3, 12), (12, 27), (27, 48))


class Restorer(nn.Module):
    """`near`: with the neighbours; without, the row alone. Everything in units of the training rows' spread (`mean`, `std` [56]; `error` [2, 48]: that of what the coding took, by path)."""

    def __init__(self, mean, std, error, step: float, near: bool, width: int = 256, heads: int = 8):
        super().__init__()
        for k, v in (("mean", mean), ("std", std), ("error", error)):
            self.register_buffer(k, v)
        self.near, self.heads, self.step = near, heads, step
        w = width
        self.own = nn.Sequential(nn.Linear(58, w), nn.GELU(), nn.Linear(w, w), nn.GELU())
        if near:
            self.token = nn.Sequential(nn.Linear(48 + 8 + 8 + 1 + 3 + 2, w), nn.GELU(), nn.Linear(w, w), nn.GELU())
            self.query, self.key, self.value = nn.Linear(w, 16 * heads), nn.Linear(w, 16 * heads), nn.Linear(w, 32 * heads)
            self.none = nn.Parameter(torch.zeros(heads))                # (a head may look away from all of them)
        inner = w + (heads * (48 + 32) if near else 0)
        self.last = nn.Sequential(nn.Linear(inner, 2 * w), nn.GELU(), nn.Linear(2 * w, w), nn.GELU(), nn.Linear(w, 96))
        nn.init.zeros_(self.last[-1].weight)
        nn.init.zeros_(self.last[-1].bias)

    def forward(self, own, fea, dec=None, other=None, off=None, far=None):
        """own [n, 56], fea [n] (its path); dec [n, K, 56], other [n, K], off [n, K, 3], far [n, K]. The correction [n, 48]."""
        x = (own - self.mean) / self.std
        mean = far.mean(1, keepdim=True).clamp_min(1e-9) if self.near else None
        size = own[:, 49:52].max(1, keepdim=True).values                # (log scale)
        h = self.own(torch.cat([x, fea[:, None].float(), (torch.log(mean) - size if self.near else 0 * size).clamp(-8, 8) / 4], 1))
        if self.near:
            away = (dec[..., :48] - own[:, None, :48]) / self.std[:48]
            geo, geo_own = (dec[..., 48:] - self.mean[48:]) / self.std[48:], x[:, None, 48:]
            t = self.token(torch.cat([away, geo, geo - geo_own, other[..., None].float(), off / mean[..., None], torch.log(far.clamp_min(1e-9) / mean)[..., None].clamp(-8, 8),
                                      (torch.log(far.clamp_min(1e-9)) - size).clamp(-8, 8)[..., None] / 4], -1))
            n, K = t.shape[:2]
            a = (self.query(h).view(n, 1, self.heads, 16) * self.key(t).view(n, K, self.heads, 16)).sum(-1) / 4
            a = torch.softmax(torch.cat([a, self.none.expand(n, 1, -1)], 1), 1)[:, :K]
            h = torch.cat([h, torch.einsum("nkh,nkc->nhc", a, away).flatten(1), torch.einsum("nkh,nkhv->nhv", a, self.value(t).view(n, K, self.heads, 32)).flatten(1)], 1)
        out = self.last(h)
        return torch.where(fea[:, None], out[:, :48] * self.error[0], 0.5 * self.step * torch.tanh(out[:, 48:] * 2 * self.error[1] / self.step))


def rows_of(folder: Path, lam: float, each: int = 8192, weights: Path | None = None) -> dict:
    """Every file's rows on the card (`each` of a file at most), in half precision: own, fea, own colours (`want`), the neighbours, and what an error of the row counts (`seen`; 1 on average
    over a scene)."""
    out, files, at = None, sorted(folder.glob("*.pt")), 0
    for k, file in enumerate(files):
        r = torch.load(file, map_location="cpu", weights_only=True)
        take = torch.randperm(len(r["at"]), generator=torch.Generator().manual_seed(k))[: each]
        rows, near, here = r["at"].long()[take], r["near"].long()[take], r[lam]
        got = {"own": here["dec"][rows], "fea": here["fea"][rows], "want": (here["own"][take].float() - here["dec"][rows].float())[:, :48].half(), "dec": here["dec"][near], "other": here["fea"][near],
               "off": r["off"][take].half(), "far": r["far"][take].half(),
               "seen": (torch.load(weights / file.name, map_location="cpu", weights_only=True)["seen"][take] if weights else
                        r["seen"][take] * len(take) / r["seen"][take].sum() if "seen" in r else torch.ones(len(take)))}
        if out is None:                                                 # (room for all of them at once: joined, they would need it twice)
            out = {name: torch.empty((each * len(files), *v.shape[1:]), dtype=v.dtype, device=D) for name, v in got.items()}
        for name, v in got.items():
            out[name][at: at + len(take)].copy_(v)
        at += len(take)
    return {name: v[:at] for name, v in out.items()}


def asked(net, r: dict, i):
    take = lambda k: r[k][i].float() if r[k].dtype != torch.bool else r[k][i]                                                    # noqa: E731
    return net(take("own"), take("fea"), *([take(k) for k in ("dec", "other", "off", "far")] if net.near else [None] * 4))


@torch.no_grad()
def judged(net, r: dict) -> dict:
    """{path: [the share (%) of the squared error that is gone: all, and by degree]}."""
    left, had = torch.zeros(2, 48, device=D, dtype=torch.float64), torch.zeros(2, 48, device=D, dtype=torch.float64)
    for i in torch.arange(len(r["own"]), device=D).split(4096):
        want, got, f, w = r["want"][i].float(), asked(net, r, i), r["fea"][i], r["seen"][i, None].double()
        for p, rows in enumerate((f, ~f)):
            left[p] += ((want - got).double().pow(2) * w)[rows].sum(0)
            had[p] += (want.double().pow(2) * w)[rows].sum(0)
    out = {p: [round(100 * (1 - left[k][a: b].sum() / had[k][a: b].sum()).item(), 2) for a, b in ((0, 48), *DEGREES)] for k, p in enumerate(("fea", "feq"))}
    return {**out, "both": round(100 * (1 - left.sum() / had.sum()).item(), 2), "share of fea": round((had[0].sum() / had.sum()).item(), 3)}


def main():
    folder, out, lam, kind, steps = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), sys.argv[4], int(sys.argv[5])
    width, seed = int(sys.argv[6]) if len(sys.argv) > 6 else 256, int(sys.argv[7]) if len(sys.argv) > 7 else 0
    weights = Path(sys.argv[8]) if len(sys.argv) > 8 else None
    torch.manual_seed(seed)
    t0 = time.time()
    train, dev = (rows_of(folder / s, lam, int(os.environ.get("EACH", 8192)), weights / s if weights else None) for s in ("train", "dev"))
    n = len(train["own"])
    some = torch.arange(0, n, max(1, n // 200000), device=D)
    x, want, f, w = train["own"][some].float(), train["want"][some].float(), train["fea"][some], train["seen"][some, None]
    error = torch.stack([((want.pow(2) * w)[r].sum(0) / w[r].sum()).sqrt() for r in (f, ~f)])
    step = 2 * want[~f].abs().max().item()                              # (the values lie within half a step)
    net = Restorer(x.mean(0), x.std(0).clamp_min(1e-4), error, step, kind == "near", width).to(D)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    print(f"{n} rows to learn from, {len(dev['own'])} of dev, step {step:.4f}, {sum(p.numel() for p in net.parameters())} numbers, read in {time.time() - t0:.0f} s; "
          f"error (rms) fea {error[0].pow(2).sum().sqrt():.4f}, feq {error[1].pow(2).sum().sqrt():.4f}", flush=True)
    even = bool((train["seen"] == 1).all())
    chance = train["seen"].double().sqrt().cumsum(0).float()
    size = error.pow(2).sum(1).mean() if even else (want.pow(2).sum(1) * w[:, 0]).mean() / w[:, 0].sqrt().mean()
    curve, t0 = [], time.time()
    for k in range(1, steps + 1):
        if even:
            i, w = torch.randint(n, (2048,), device=D), 1.0
        else:                                                           # (drawn by the root of what they count, and the other root on their loss)
            i = torch.searchsorted(chance, torch.rand(2048, device=D) * chance[-1]).clamp_max(n - 1)
            w = train["seen"][i].sqrt()
        loss = ((asked(net, train, i) - train["want"][i].float()).pow(2).sum(1) * w).mean() / size
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        plan.step()
        if k % max(1, steps // 8) == 0:
            curve.append({"step": k, "seconds": round(time.time() - t0), "dev": judged(net, dev)})
            print(json.dumps(curve[-1]), flush=True)
    known = {k: v[: 200000] for k, v in train.items()}
    rec = {"lambda": lam, "kind": kind, "steps": steps, "width": width, "seed": seed, "rows": n, "curve": curve, "train": judged(net, known)}
    print("on 200,000 of the rows it learnt from:", rec["train"], flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    torch.save({"net": net.state_dict(), "step": step, "near": net.near, "width": width}, out.with_suffix(".pt"))


if __name__ == "__main__":
    main()
