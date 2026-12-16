"""E084 hand probe (descriptive, not part of any verdict): the scale of FM's representations y_j (the head's query and
logit inputs) per stream, and how the gradient of the bits with respect to the memory logits spreads over rows.

On 8,192 rows with memory of dev's first scene (the first ROWS Gaussians of its first part), with a checkpoint of M:
  - per stream and group: row norms of y_j (median, 99th percentile, max, max / median), and of the logit head's
    hidden layer;
  - per stream: d bits / d memory logit per row (summed over the row's channels): share of rows with a negative
    gradient (raising the memory weight lowers their bits), the share of the total |gradient| carried by the top 1 %
    rows, and the sum's sign.
Usage: python e084_scale_probe.py <checkpoint.pt> [rows]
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
from gsclab.fcgs_dict import STREAMS, _rows, _stream_tensors     # noqa: E402
from gsclab.fcgs_entropy import Grids, prepare                   # noqa: E402
from gsclab.fcgs_memory import Positions, candidate_features, group_bits     # noqa: E402
from gsclab.fcgs_train import parts_of, splits                   # noqa: E402

ckpt = sys.argv[1]
ROWS = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
t0 = time.time()
cfg = T.load_config("/workspace/3DGS-Compression/configs/fcgs/e084.yaml", ["arm=M", "seed=0", f"checkpoint={ckpt}"])
model, extras, heads = T.trained_heads(cfg)
ply = splits()["dev"][0]
xyz, fea, _ = parts_of(ply, device="cpu")
p = prepare(model, xyz[:ROWS].cuda(), fea[:ROWS].cuda())


def spread(v: torch.Tensor) -> dict:
    v = v.float()
    med = v.median().item()
    return {"median": med, "p99": torch.quantile(v, 0.99).item(), "max": v.max().item(),
            "max_over_median": v.max().item() / max(med, 1e-30)}


out = {"checkpoint": ckpt, "rows": ROWS}
for s in STREAMS:
    grids = Grids(model, p, s)
    n = grids.n
    pos = Positions(grids.xyz, grids.cum)
    found = pos.near(np.arange(n), cfg["candidates"])
    _, x_all, q_all = _stream_tensors(p, s)
    q = torch.ones(x_all.shape[1], device=x_all.device) if q_all is None else q_all[0].float()
    vidx = np.nonzero(found["valid"])[0]
    gen = torch.Generator().manual_seed(0)
    take = np.sort(vidx[torch.randperm(len(vidx), generator=gen)[:8192].numpy()])
    idx = torch.as_tensor(take, device=grids.xyz.device)
    r = _rows(p, s, grids, idx, grids.context(idx))
    r = {k: v.float() if k in ("x", "q") else v for k, v in r.items()}
    sub = {k: v[take] for k, v in found.items()}
    feats = candidate_features(x_all.float(), q, sub, pos.offsets(take, sub), "cuda")
    head = heads[s]
    comps, ys = T.base_components(model, extras[s], s, r)
    rec = {"y_norm": [], "hidden_norm": []}
    for j, y in enumerate(ys):
        rec["y_norm"].append(spread(y.norm(dim=-1)))
    with torch.enable_grad():
        parts = head._forward(ys, feats, r["q"][0])
        grads = torch.zeros(len(take), device="cuda")
        for j, sl in enumerate(head.slices):
            means, width, logit, logw = parts[j]
            logit = logit.detach().requires_grad_(True)
            base = [(m[:, sl], sd[:, sl], lg[:, sl]) for m, sd, lg in comps]
            b = group_bits(r["x"][:, sl], r["q"][:, sl], base, (means.detach(), width.detach(), logit, logw.detach()))
            g, = torch.autograd.grad(b.sum(), logit)
            grads += g.sum(-1)
            stats_in = torch.cat([ys[j], torch.zeros(len(take), 6, device="cuda")], -1)
            hidden = head.logit_head[1](head.logit_head[0](stats_in))
            rec["hidden_norm"].append(spread(hidden.detach().norm(dim=-1)))
    a = grads.abs()
    top = torch.topk(a, max(1, len(take) // 100)).values.sum().item()
    rec.update(neg_share=float((grads < 0).float().mean()), top1pct_share=top / max(a.sum().item(), 1e-30),
               grad_sum=grads.sum().item(), grad_sum_without_top1pct=(grads.sum() - grads[torch.topk(a, max(1, len(take) // 100)).indices].sum()).item())
    out[s] = rec
    print(s, json.dumps(rec), flush=True)
    del grids, r, feats, comps, ys, parts
    torch.cuda.empty_cache()
out["seconds"] = round(time.time() - t0, 1)
print(json.dumps({"seconds": out["seconds"], "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)}))
json.dump(out, open("e084_scale_probe.json", "w"), indent=1)
