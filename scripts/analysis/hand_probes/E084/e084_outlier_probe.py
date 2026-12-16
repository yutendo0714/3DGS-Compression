"""Hand probe (descriptive, not part of any verdict): the rows whose FM representation y_j is an outlier (norm above
100 x the stream's median), on dev's first scene, all coded rows of the first ROWS Gaussians of its first part.

Per stream: the share of outlier rows, the norms of their inputs (spatial context, hyperprior symbols) against the
other rows', their symbols' magnitudes (in steps), and their share of FM's bits (FCGS's three components plus E069's
FM fourth, ideal bits). No memory head is used: the frozen FM of E084's base (E069 FM seed 0, 80,000 steps).
Usage: python e084_outlier_probe.py [rows]
"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.set_num_threads(4)
torch.cuda.set_per_process_memory_fraction(4.0 / 23.9)

from gsclab import fcgs_memory_train as T                       # noqa: E402
from gsclab.fcgs_dict import STREAMS, _rows                      # noqa: E402
from gsclab.fcgs_entropy import Grids, prepare                   # noqa: E402
from gsclab.fcgs_memory import group_bits, group_slices         # noqa: E402
from gsclab.fcgs_train import parts_of, splits                   # noqa: E402

ROWS = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
PIECE = 8192
t0 = time.time()
model, extras = T.base(0)
ply = splits()["dev"][0]
xyz, fea, _ = parts_of(ply, device="cpu")
p = prepare(model, xyz[:ROWS].cuda(), fea[:ROWS].cuda())
out = {"scene": str(ply), "rows": ROWS}
for s in STREAMS:
    grids = Grids(model, p, s)
    n = grids.n
    ynorm, ctxn, hypn, xabs, bits = [], [], [], [], []
    with torch.no_grad():
        for a in range(0, n, PIECE):
            idx = torch.arange(a, min(a + PIECE, n), device=grids.xyz.device)
            r = _rows(p, s, grids, idx, grids.context(idx))
            r = {k: v.float() if k in ("x", "q") else v for k, v in r.items()}
            comps, ys = T.base_components(model, extras[s], s, r)
            ynorm.append(torch.stack([y.norm(dim=-1) for y in ys], -1).max(-1).values)
            ctxn.append(r["ctx"].float().norm(dim=-1))
            hypn.append(r["hyper"].float().norm(dim=-1))
            xabs.append((r["x"] / r["q"]).abs().max(-1).values)
            b = 0
            for sl in group_slices(s):
                b = b + group_bits(r["x"][:, sl], r["q"][:, sl], [(m[:, sl], sd[:, sl], lg[:, sl]) for m, sd, lg in comps],
                                   None).sum(-1)
            bits.append(b)
    ynorm, ctxn, hypn, xabs, bits = (torch.cat(t).double() for t in (ynorm, ctxn, hypn, xabs, bits))
    med = ynorm.median()
    odd = ynorm > 100 * med
    rec = {"coded_rows": n, "y_norm_median": med.item(), "outlier_rows": int(odd.sum()),
           "outlier_share": float(odd.double().mean()),
           "outlier_bits_share": float(bits[odd].sum() / bits.sum()),
           "bits_per_row_outlier": float(bits[odd].mean()) if odd.any() else None,
           "bits_per_row_other": float(bits[~odd].mean()),
           "ctx_norm_outlier_median": float(ctxn[odd].median()) if odd.any() else None,
           "ctx_norm_other_median": float(ctxn[~odd].median()), "ctx_norm_other_max": float(ctxn[~odd].max()),
           "hyper_norm_outlier_median": float(hypn[odd].median()) if odd.any() else None,
           "hyper_norm_other_median": float(hypn[~odd].median()),
           "x_steps_max_outlier_median": float(xabs[odd].median()) if odd.any() else None,
           "x_steps_max_other_median": float(xabs[~odd].median()),
           "y_norm_quantiles": [float(torch.quantile(ynorm.float(), q)) for q in (0.5, 0.9, 0.99, 0.999, 1.0)],
           "rows_y_over_10x_median": int((ynorm > 10 * med).sum())}
    out[s] = rec
    print(s, json.dumps(rec), flush=True)
    del grids
    torch.cuda.empty_cache()
out["seconds"] = round(time.time() - t0, 1)
print(json.dumps({"seconds": out["seconds"], "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)}))
json.dump(out, open("e084_outlier_probe.json", "w"), indent=1)
