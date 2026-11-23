"""Sanity check of gsclab.models.anchor_geometry (not a gate, not a prediction of any training's result): how much
of a trained run's decoded attributes small MLPs explain (R^2 on held-out anchors) from the position alone (what
COSA's coordinate encoder sees), from the neighbourhood description, and from both.

    OMP_NUM_THREADS=4 python -m gsclab.probes.geo_information <run with point_cloud/decoded.ply> [grid size]

The grid size is the codec's anchor_grid_size (mipnerf360: 0.002).
"""
import sys
import numpy as np
import torch
from plyfile import PlyData
from gsclab.models import anchor_geometry as ag

torch.set_num_threads(4)
run = sys.argv[1]
grid = float(sys.argv[2]) if len(sys.argv) > 2 else 0.002
v = PlyData.read(f"{run}/point_cloud/decoded.ply")["vertex"]
names = [p.name for p in v.properties]
xyz = np.column_stack((v["x"], v["y"], v["z"])).astype(np.float64)
coords = np.round(xyz / grid).astype(np.int64)
coords -= coords.min(0)
scales = np.column_stack([v[n] for n in names if n.startswith("scale_")]).astype(np.float32)
offsets = np.column_stack([v[n] for n in names if n.startswith("f_offset_")]).astype(np.float32).reshape(len(xyz), 3, -1)
targets = {"log position scaling (scale_0)": scales[:, 0], "log Gaussian scaling (mean of scale_3..5)": scales[:, 3:].mean(1),
           "log offset spread": np.log(np.linalg.norm(offsets, axis=1).mean(1) + 1e-6)}
desc = ag.describe(coords).numpy()
pos = (coords / coords.max(0) * 2 - 1).astype(np.float32)
rng = np.random.default_rng(0)
order = rng.permutation(len(xyz)); cut = int(0.8 * len(xyz)); tr, te = order[:cut], order[cut:]

def r2(inputs, y):
    x = torch.from_numpy(inputs); y = torch.from_numpy((y - y[tr].mean()) / y[tr].std()).float()
    mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
    x = (x - mu) / sd
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 64), torch.nn.GELU(), torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    for epoch in range(40):
        for idx in torch.from_numpy(tr).split(4096):
            loss = (net(x[idx])[:, 0] - y[idx]).square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        e = (net(x[te])[:, 0] - y[te]).square().mean()
    return float(1 - e / y[te].var())

for name, y in targets.items():
    print(f"{name}: R2 position {r2(pos, y):.3f}, description {r2(desc, y):.3f}, both {r2(np.concatenate((pos, desc), 1), y):.3f}", flush=True)
