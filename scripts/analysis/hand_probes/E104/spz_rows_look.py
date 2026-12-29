"""How much of what SPZ's rounding takes from the colours the rows around a row can tell, before any training: a weighted linear fit (half of the rows, read on the other half) of the rows' errors from the plain
numbers that E103's last layer reads (the row's own 56, the averages of its 4 and of its 32 nearest, the next 32). Exploratory, dev only, on the processor.
spz_rows_look.py <dev's scenes, by size> [settings]"""
import sys, time
from pathlib import Path
import numpy as np, torch
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from gsclab import fcgs_bridge as fb
from gsclab.fcgs_train import scene_id, splits
from gsclab.spz_restorer import SETTINGS, given_back
torch.set_num_threads(4)
dev = sorted(splits()["dev"], key=lambda p: p.stat().st_size)
for k in sys.argv[1].split(","):
    ply = dev[int(k)]
    xyz, fea = fb.read_gaussians_cpu(ply)
    t0 = time.time()
    who = torch.from_numpy(cKDTree(xyz.numpy()).query(xyz.numpy(), 65, workers=4)[1][:, 1:]).long()
    size = fea[:, 49:52].exp().sort(1, descending=True).values
    weight = torch.sigmoid(fea[:, 48]) * size[:, 0] * size[:, 1]                                # (opacity x area: what a row counts, roughly)
    weight = weight.clamp_max(weight.quantile(0.999)) if len(weight) < 16_000_000 else weight
    for bits in (float(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "5.4").split(",")):
        pos, dec = given_back(xyz, fea, SETTINGS[bits])
        dec[:, 48].clamp_(-7, 7)
        off, std = (fea - dec)[:, :48], dec.std(0) + 1e-6
        x = [(dec - dec.mean(0)) / std]
        for a, b in ((0, 4), (0, 32), (32, 64)):
            x.append(torch.cat([((dec[who[i, a: b]].mean(1) - dec[i]) / std) for i in torch.arange(len(dec)).split(100_000)]))
        x = torch.cat([*x, torch.ones(len(dec), 1)], 1)
        half = torch.rand(len(x), generator=torch.Generator().manual_seed(0)) < 0.5
        of = lambda rows: ((x[rows] * weight[rows, None]).T.double() @ x[rows].double(), (x[rows] * weight[rows, None]).T.double() @ off[rows].double())
        gone = {}
        for name, use in (("own", slice(0, 56)), ("own + 4 + 32", slice(0, 168)), ("own + 4 + 32 + next 32", slice(0, 224))):
            cols = torch.cat([torch.arange(*use.indices(225)), torch.tensor([224])])
            left = 0
            for fit in (half, ~half):
                xx, xy = of(fit)
                xx = xx[cols][:, cols]
                d = torch.linalg.solve(xx + 1e-4 * torch.diag(torch.diagonal(xx)), xy[cols])
                e = off[~fit].double() - x[~fit][:, cols].double() @ d
                left = left + (e.pow(2) * weight[~fit, None]).sum(0)
            whole = (off.double().pow(2) * weight[:, None]).sum(0)
            gone[name] = [round(100 * (1 - float(left[c].sum() / whole[c].sum())), 1) for c in (slice(0, 3), slice(3, 12), slice(12, 27), slice(27, 48))]
        whole = (off.double().pow(2) * weight[:, None]).sum(0) / weight.sum()
        print(scene_id(ply)[:12], len(dec), "bits", bits, "| squared error by degree (0..3), x 1e-3:", [round(1e3 * float(whole[c].sum()), 3) for c in (slice(0, 3), slice(3, 12), slice(12, 27), slice(27, 48))],
              "| % of it gone by degree:", gone, f"{time.time() - t0:.0f} s", flush=True)
