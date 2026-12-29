"""The bits of a later part's octree nodes under small networks that read the octree around a node, without and with what the first part's rows say of its children (octree_memory_draw.py); fitted on half of the scenes,
read on the others. octree_memory_fit.py <file> [steps] [width]"""
import json, math, sys, time
import numpy as np, torch
torch.set_num_threads(4); torch.manual_seed(0)
got = torch.load(sys.argv[1], weights_only=False); names = list(got)
steps, width = int(sys.argv[2]) if len(sys.argv) > 2 else 3000, int(sys.argv[3]) if len(sys.argv) > 3 else 256
bits8 = lambda b: ((b[..., None] >> torch.arange(8)) & 1).flatten(-2).float()
ARMS = {"octree": ("octree",), "+ counts": ("octree", "counts"), "+ shapes": ("octree", "shapes"), "+ both": ("octree", "counts", "shapes")}


def rows(sid):
    f, y, w, level = {"octree": [], "counts": [], "shapes": []}, [], [], []
    for L, r in got[sid]["levels"].items():
        t = {k: torch.from_numpy(np.asarray(r[k])).long() for k in ("occ", "near", "causal", "up", "which")}
        n = len(t["occ"])
        lv = torch.zeros(n, 16); lv[:, L] = 1
        f["octree"].append(torch.cat([t["near"].float(), bits8(t["causal"]), bits8(t["up"][:, None]), torch.nn.functional.one_hot(t["which"], 8).float(), lv, torch.full((n, 1), math.log(max(r["nodes"], 1)) / 14)], 1))
        f["counts"].append(torch.from_numpy(r["many"].astype(np.float32)))
        share = torch.from_numpy(r["share"].astype(np.float32)).flatten(1)
        f["shapes"].append(torch.cat([(share + 2.08) / 2, torch.from_numpy(r["total"].astype(np.float32)) / 5, torch.from_numpy(r["far"].astype(np.float32)) / 3], 1))
        y.append(t["occ"]); w.append(torch.full((n,), r["nodes"] / n / got[sid]["n"])); level.append(torch.full((n,), L))
    return {k: torch.cat(v) for k, v in f.items()}, torch.cat(y), torch.cat(w), torch.cat(level)


data = {s: rows(s) for s in names}
out = {s: {"n": got[s]["n"], "G-PCC": got[s]["gpcc"] / got[s]["n"], "double": 1 - got[s]["leaves"] / got[s]["n"]} for s in names}
for fold in (0, 1):
    train, test = names[fold::2], names[1 - fold::2]
    f = {k: torch.cat([data[s][0][k] for s in train]) for k in ("octree", "counts", "shapes")}
    y, w = (torch.cat([data[s][k] for s in train]) for k in (1, 2))
    nets = {}
    for k, who in ARMS.items():
        torch.manual_seed(0)
        D = sum(f[v].shape[1] for v in who)
        nets[k] = torch.nn.Sequential(torch.nn.Linear(D, width), torch.nn.SiLU(), torch.nn.Linear(width, width), torch.nn.SiLU(), torch.nn.Linear(width, 255))
    opt = torch.optim.Adam([p for net in nets.values() for p in net.parameters()], 2e-3)
    cum, begin = torch.cumsum((w / w.sum()).double(), 0), time.time()
    for t in range(steps):
        for g in opt.param_groups:
            g["lr"] = 2e-3 * 0.5 * (1 + math.cos(math.pi * t / steps))
        i = torch.searchsorted(cum, torch.rand(2048, dtype=torch.float64)).clamp(max=len(y) - 1)
        loss = sum(torch.nn.functional.cross_entropy(net(torch.cat([f[v][i] for v in ARMS[k]], 1)), y[i] - 1) for k, net in nets.items())
        opt.zero_grad(); loss.backward(); opt.step()
        if t % 500 == 0:
            print(f"fold {fold} step {t}: {loss.item() / len(nets) / math.log(2):.4f} bits a node, {time.time() - begin:.0f} s", flush=True)
    with torch.no_grad():
        for s in test:
            f1, y1, w1, lv = data[s]
            for k, net in nets.items():
                b = torch.cat([torch.nn.functional.cross_entropy(net(torch.cat([f1[v][a: a + 20_000] for v in ARMS[k]], 1)), y1[a: a + 20_000] - 1, reduction="none") for a in range(0, len(y1), 20_000)]) / math.log(2) * w1
                out[s][k] = [float(b[lv == L].sum()) for L in range(16)]
for s, r in out.items():
    print(s[:12], f"{r['n']} points, G-PCC {r['G-PCC']:.3f};", "; ".join(f"{k} {sum(r[k]):.3f}" for k in ARMS), f"({100 * r['double']:.2f} % double points not counted)")
for k in ARMS:
    v = [100 * (1 - sum(r[k]) / r["G-PCC"]) for r in out.values()]
    u = [100 * (1 - sum(r[k]) / sum(r["octree"])) for r in out.values()]
    b = [sum(r["octree"]) - sum(r[k]) for r in out.values()]
    se = lambda x: np.std(x, ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
    print(f"{k:10s} {np.mean(v):+.2f} +- {se(v):.2f} % less than G-PCC; {np.mean(u):+.2f} +- {se(u):.2f} % less than the octree alone ({np.mean(b):.3f} bits a point)")
print("by level, bits a point (octree / + both):", " ".join(f"{np.mean([r['octree'][L] for r in out.values()]):.2f}/{np.mean([r['+ both'][L] for r in out.values()]):.2f}" for L in range(16)))
json.dump(out, open(sys.argv[1] + ".json", "w"))
