"""shape_fit.py <shape_*.pt ...>: what a map of the normal scores learnt by counting on the first half of the rows takes off the second half's bits (shape_check.py's scores)"""
import math, sys
from pathlib import Path
import torch

torch.set_num_threads(4)
EDGES = torch.cat([torch.tensor([-40.0, -8, -6, -5, -4.5, -4]), torch.arange(-3.75, 3.76, 0.25), torch.tensor([4, 4.5, 5, 6, 8, 40.0])]).double()


def between(a, b):
    """N(0, 1)'s mass in [a, b], from the nearer tail."""
    flip = a + b > 0
    a, b = torch.where(flip, -b, a), torch.where(flip, -a, b)
    return 0.5 * (torch.erfc(-b / math.sqrt(2)) - torch.erfc(-a / math.sqrt(2)))


def parts(low, high):
    """[n, J] the mass of a symbol's bin in each part of the normal scores."""
    a = low[:, None].clamp(EDGES[:-1], EDGES[1:])
    b = high[:, None].clamp(EDGES[:-1], EDGES[1:])
    return between(a, b).clamp_min(0)


BASE = between(EDGES[:-1], EDGES[1:])


def fit(M, prior, rounds=30):
    """h [J] >= 0 with sum BASE h = 1: the density of the scores against N(0, 1), by EM; `prior` symbols that say h = 1."""
    h = torch.ones(len(BASE), dtype=torch.double)
    for _ in range(rounds):
        r = M * h
        r = r / r.sum(1, keepdim=True).clamp_min(1e-300)
        c = r.sum(0) + prior * BASE
        h = c / c.sum() / BASE
    return h


for path in sys.argv[1:]:
    d = torch.load(path, weights_only=True)
    low, high, bits, spread = (d[k].double() for k in ("low", "high", "bits", "spread"))
    n, C = bits.shape
    half = n // 2
    total = bits[half:].sum()
    keep = {k: 0.0 for k in ("per channel", "in sample", "by the spread", "by the previous channel's score", "shift and stretch only")}
    worst = []
    for c in range(C):
        M = parts(low[:, c], high[:, c])
        base = -torch.log2(M.sum(1).clamp_min(1e-12))
        a, b = M[:half], M[half:]
        now = lambda h, m: -torch.log2((m * h).sum(1).clamp_min(1e-12))  # noqa: E731
        gain = float((base[half:] - now(fit(a, 64), b)).sum())
        keep["per channel"] += gain
        keep["in sample"] += float((base[half:] - now(fit(b, 1), b)).sum())
        worst.append(gain / float(base[half:].sum()))
        mid = (0.5 * (low[:, c] + high[:, c])).clamp(-4, 4)
        w = mid[:half]
        shift, stretch = w.mean(), w.std()
        bb = between((low[half:, c] - shift) / stretch, (high[half:, c] - shift) / stretch).clamp_min(1e-12)
        keep["shift and stretch only"] += float((base[half:] + torch.log2(bb)).sum())
        for name, v in (("by the spread", spread[:, c]), ("by the previous channel's score", (0.5 * (low[:, c - 1] + high[:, c - 1])).clamp(-4, 4) if c else None)):
            if v is None:
                keep[name] += gain
                continue
            t1, t2 = v[:half].quantile(1 / 3), v[:half].quantile(2 / 3)
            cls = (v > t1).long() + (v > t2).long()
            for k in range(3):
                i, j = cls[:half] == k, cls[half:] == k
                if j.any():
                    keep[name] += float((base[half:][j] - now(fit(a[i], 64), b[j])).sum())
    print(f"{Path(path).stem}: {n} rows, {C} channels, {float(bits.mean(0).sum()):.2f} bits a row; off the second half: " + ", ".join(f"{k} {100 * v / float(total):+.3f} %" for k, v in keep.items()))
    print("  per channel (%):", [round(100 * v, 2) for v in worst])
    z = (0.5 * (low + high)).clamp(-6, 6)
    print(f"  scores: mean {float(z.mean()):+.3f}, spread {float(z.std()):.3f}, share beyond 3: {float((z.abs() > 3).double().mean()):.4f} (N(0,1): 0.0027)")
