"""How many bits the mask needs when a small network reads the masks of the nearest rows decoded before: fitted on half of the scenes, read on the other half, both ways. fit.py <file>"""
import math, sys, time
import numpy as np, torch
torch.set_num_threads(3); torch.manual_seed(0)
got = torch.load(sys.argv[1], weights_only=False)
names = list(got)

def rows(sid):
    r = got[sid]
    d, m, near, x = (torch.from_numpy(np.asarray(r[k])).float() for k in ("d", "m", "near", "x"))
    K = d.shape[1]
    here = near.clamp_min(1e-7).log().mean(-1, keepdim=True)                                  # the point's own scale
    ld = d.clamp_min(1e-7).log()
    s = 2 * m - 1
    p = torch.full((len(x), 1), r["p"])
    logit = torch.log(p / (1 - p))
    kern = []
    for h in (0.5, 1.0, 2.0, 4.0):
        w = torch.exp(-0.5 * (d / (h * d[:, :1].clamp_min(1e-7) + 1e-9)) ** 2) + 1e-12
        kern.append(((w * m).sum(-1, keepdim=True) + 0.5 * p) / (w.sum(-1, keepdim=True) + 0.5))
    f = torch.cat([s, (ld - here).clamp(-6, 6), logit, torch.from_numpy(r["seen"])[:, None].clamp_min(1e-4).log(), *kern, near.clamp_min(1e-7).log() - here, m.mean(-1, keepdim=True)], -1)
    return f, x, p[:, 0]

data = {s: rows(s) for s in names}
def bits(q, x): return -(x * torch.log2(q.clamp(1e-6, 1)) + (1 - x) * torch.log2((1 - q).clamp(1e-6, 1)))
out = {}
for fold in (0, 1):
    train, test = names[fold::2], names[1 - fold::2]
    f, x = torch.cat([data[s][0] for s in train]), torch.cat([data[s][1] for s in train])
    mu, sd = f.mean(0), f.std(0).clamp_min(1e-3)
    net = torch.nn.Sequential(torch.nn.Linear(f.shape[1], 64), torch.nn.SiLU(), torch.nn.Linear(64, 64), torch.nn.SiLU(), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    steps = 2500
    turn = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for t in range(steps):
        i = torch.randint(len(f), (2048,))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net((f[i] - mu) / sd)[:, 0], x[i])
        opt.zero_grad(); loss.backward(); opt.step(); turn.step()
    with torch.no_grad():
        for s in test:
            f1, x1, p1 = data[s]
            b, b0 = bits(torch.sigmoid(net((f1 - mu) / sd)[:, 0]), x1), bits(p1, x1)
            seen = torch.from_numpy(got[s]["seen"])
            out[s] = (float(b0.mean()), float(b.mean()), [float(b[(seen >= lo) & (seen < hi)].mean()) for lo, hi in ((0, 0.1), (0.1, 0.3), (0.3, 1))], got[s]["n"])
for s, (b0, b, by, n) in out.items():
    print(s[:12], n, f"alone {b0:.4f}, with the neighbours {b:.4f} ({100 * (1 - b / b0):.1f} % less); by the share seen before (<0.1, <0.3, 0.5): " + " ".join(f"{v:.3f}" for v in by))
v = [100 * (1 - b / b0) for b0, b, _, _ in out.values()]
print(f"mean {np.mean(v):.2f} +- {np.std(v, ddof=1) / math.sqrt(len(v)):.2f} % of the mask's bits, {len(v)} scenes")
