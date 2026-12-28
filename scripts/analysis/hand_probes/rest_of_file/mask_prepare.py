"""The mask (which Gaussians take the fea path) of dev scenes on the CPU, with the masks of the K nearest rows decoded before (random order, stages that double). prepare.py <lambda> <out.pt> <scenes>"""
import math, sys, time
from pathlib import Path
import numpy as np, torch
from scipy.spatial import cKDTree
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4] / "src"))
from gsclab import fcgs_bridge as F
from gsclab.fcgs_train import splits, scene_id

lam, out, count = float(sys.argv[1]), sys.argv[2], int(sys.argv[3])
torch.set_num_threads(2)
K = 24
state = torch.load(F.FCGS_ROOT / "checkpoints" / f"checkpoint_{lam}.pkl", map_location="cpu", weights_only=True)
w = {k.removeprefix("Encoder_mask."): v for k, v in state.items() if k.startswith("Encoder_mask.")}
net = torch.nn.Sequential(torch.nn.Linear(w["0.weight"].shape[1], w["0.weight"].shape[0]), torch.nn.LeakyReLU(), torch.nn.Linear(*w["2.weight"].shape[::-1]), torch.nn.LeakyReLU(),
                          torch.nn.Linear(*w["4.weight"].shape[::-1]), torch.nn.Sigmoid())
net.load_state_dict(w)
got = {}
plys = sorted(splits()["dev"], key=lambda p: p.stat().st_size)[:count]
for ply in plys:
    t0 = time.time()
    xyz, fea = F.read_gaussians_cpu(ply)
    n = len(xyz)
    with torch.no_grad():
        mask = torch.cat([net(c)[:, 0] > 0.01 for c in fea.split(200_000)]).numpy()
    g = np.random.default_rng(1)
    order = g.permutation(n)
    p, m = xyz.numpy()[order].astype(np.float64), mask[order]
    edges = [0] + [math.ceil(n / 2 ** k) for k in range(7, -1, -1)]
    pick = np.zeros(n, bool); pick[g.permutation(n)[: 60_000]] = True
    rows = []
    allp = cKDTree(p)
    for a, b in zip(edges[1:-1], edges[2:]):
        at = np.arange(a, b)[pick[a:b]]
        d, i = cKDTree(p[:a]).query(p[at], K, workers=2)
        near, _ = allp.query(p[at], 9, workers=2)                    # the decoder knows every position
        rows.append((np.full(len(at), a / n), d, m[i], near[:, 1:], m[at], i))
    got[scene_id(ply)] = {"n": n, "p": float(m.mean()), "first": edges[1] / n, "seen": np.concatenate([r[0] for r in rows]).astype(np.float32),
                          **{k: np.concatenate([r[j] for r in rows]) for j, k in ((1, "d"), (2, "m"), (3, "near"), (4, "x"))}}
    q = m.mean()
    print(scene_id(ply)[:12], n, f"p {q:.4f} entropy {-(q * math.log2(q) + (1 - q) * math.log2(1 - q)):.4f} agree with the nearest {float((got[scene_id(ply)]['m'][:, 0] == got[scene_id(ply)]['x']).mean()):.4f}", f"{time.time() - t0:.0f} s", flush=True)
torch.save(got, out)
