"""The bits of the drawn octree nodes under a small network that reads 26 neighbours, the child bytes of the 7 neighbours coded before, the parent's byte and the level; fitted on half of the
scenes, read on the others. octree_fit.py <file> <seconds for each half>"""
import math, sys, time
import numpy as np, torch
torch.set_num_threads(4); torch.manual_seed(0)
got = torch.load(sys.argv[1], weights_only=False); names = list(got)
bits8 = lambda b: ((b[..., None] >> torch.arange(8)) & 1).flatten(-2).float()
def rows(sid):
    f, y, w = [], [], []
    for L, r in got[sid]["levels"].items():
        t = {k: torch.from_numpy(np.asarray(r[k])).long() for k in ("occ", "near", "causal", "up", "which")}
        n = len(t["occ"])
        lv = torch.zeros(n, 16); lv[:, L] = 1
        f.append(torch.cat([t["near"].float(), bits8(t["causal"]), bits8(t["up"][:, None]), torch.nn.functional.one_hot(t["which"], 8).float(), lv, torch.full((n, 1), math.log(max(r["nodes"], 1)) / 14)], 1))
        y.append(t["occ"]); w.append(torch.full((n,), r["nodes"] / n))
    return torch.cat(f), torch.cat(y), torch.cat(w)
data = {s: rows(s) for s in names}
D = next(iter(data.values()))[0].shape[1]
out = {}
for fold in (0, 1):
    train, test = names[fold::2], names[1 - fold::2]
    f, y, w = (torch.cat([data[s][k] for s in train]) for k in range(3))
    net = torch.nn.Sequential(torch.nn.Linear(D, 192), torch.nn.SiLU(), torch.nn.Linear(192, 192), torch.nn.SiLU(), torch.nn.Linear(192, 255))
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    begin, limit, t = time.time(), float(sys.argv[2]), 0
    p = (w / w.sum()).double()
    cum = torch.cumsum(p, 0)
    while (done := (time.time() - begin) / limit) < 1:
        for g in opt.param_groups: g["lr"] = 2e-3 * 0.5 * (1 + math.cos(math.pi * done))
        i = torch.searchsorted(cum, torch.rand(2048, dtype=torch.float64)).clamp(max=len(f) - 1)
        loss = torch.nn.functional.cross_entropy(net(f[i]), y[i] - 1)
        opt.zero_grad(); loss.backward(); opt.step(); t += 1
    with torch.no_grad():
        for s in test:
            f1, y1, w1 = data[s]
            b = torch.cat([torch.nn.functional.cross_entropy(net(a), c - 1, reduction="none") for a, c in zip(f1.split(50_000), y1.split(50_000))]) / math.log(2)
            r = got[s]
            dup = r["n"] - r["leaves"]
            out[s] = (r["gpcc"] / r["n"], float((b * w1).sum()) / r["n"], dup / r["n"], t)
for s, (g, b, d, t) in out.items():
    print(s[:12], f"G-PCC {g:.3f}, network {b:.3f} bits a point ({100 * (1 - b / g):+.1f} % less; {100 * d:.2f} % double points not counted), {t} steps")
v = [100 * (1 - b / g) for g, b, _, _ in out.values()]
print(f"mean {np.mean(v):.2f} +- {np.std(v, ddof=1) / math.sqrt(len(v)):.2f} % of G-PCC's bits")
