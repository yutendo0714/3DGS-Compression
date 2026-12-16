"""E084 hand probe (descriptive, not part of any verdict): why feq's memory does not learn while fea's and geo's do.

On dev's first scene, the first ROWS Gaussians of its first part, with a checkpoint of the M arm:
  - per stream: rows with memory (valid), the share of elements whose nearest candidate's symbol equals the row's
    (E083 found fea 97.7 %, feq 22.4 %, geo 4.7 % with G), the head's memory logits and widths (in steps),
  - on 8,192 rows with memory: ideal bits with and without the head (saving), and the gradient of the bits with
    respect to the memory logit's bias (negative: raising the memory weight lowers the bits).
Usage: python e084_feq_probe.py <checkpoint.pt> [rows]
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
from gsclab.fcgs_memory import Positions, candidate_features     # noqa: E402
from gsclab.fcgs_train import parts_of, splits                   # noqa: E402

ckpt = sys.argv[1]
ROWS = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
t0 = time.time()
cfg = T.load_config("/workspace/3DGS-Compression/configs/fcgs/e084.yaml", ["arm=M", "seed=0", f"checkpoint={ckpt}"])
model, extras, heads = T.trained_heads(cfg)
ply = splits()["dev"][0]
xyz, fea, _ = parts_of(ply, device="cpu")
p = prepare(model, xyz[:ROWS].cuda(), fea[:ROWS].cuda())
out = {"checkpoint": ckpt, "scene": str(ply), "rows": ROWS}
for s in STREAMS:
    grids = Grids(model, p, s)
    n = grids.n
    pos = Positions(grids.xyz, grids.cum)
    found = pos.near(np.arange(n), cfg["candidates"])
    _, x_all, q_all = _stream_tensors(p, s)
    q = torch.ones(x_all.shape[1], device=x_all.device) if q_all is None else q_all[0].float()
    sym = torch.round(x_all.float() / q)
    valid = torch.as_tensor(found["valid"], device=sym.device)
    i0 = torch.as_tensor(np.where(found["i"][:, 0] >= 0, found["i"][:, 0], 0), device=sym.device)
    match = (sym[valid] == sym[i0[valid]]).float().mean().item()
    same_pos = float((found["d2"][found["valid"], 0] == 0).mean())
    vidx = np.nonzero(found["valid"])[0]
    gen = torch.Generator().manual_seed(0)
    take = np.sort(vidx[torch.randperm(len(vidx), generator=gen)[:8192].numpy()])
    idx = torch.as_tensor(take, device=grids.xyz.device)
    r = _rows(p, s, grids, idx, grids.context(idx))
    r = {k: v.float() if k in ("x", "q") else v for k, v in r.items()}
    sub = {k: v[take] for k, v in found.items()}
    feats = candidate_features(x_all.float(), q, sub, pos.offsets(take, sub), "cuda")
    head = heads[s]
    with torch.no_grad():
        comps, ys = T.base_components(model, extras[s], s, r)
        fm = T.rows_bits(model, extras[s], head, s, r, feats, memory=False, base=(comps, ys))
        mem = T.rows_bits(model, extras[s], head, s, r, feats, memory=True, base=(comps, ys))
        parts = head(ys, feats, r["q"][0])
    bias = head.logit_head[-1].bias
    bias.requires_grad_(True)
    with torch.enable_grad():
        b = T.rows_bits(model, extras[s], head, s, r, feats, memory=True, base=(comps, ys))
        b.sum().backward()
    logits = torch.cat([t[2].flatten() for t in parts])
    widths = torch.cat([(t[1] / r["q"][0][head.slices[j]]).flatten() for j, t in enumerate(parts)])
    out[s] = {
        "coded_rows": n, "valid_share": float(found["valid"].mean()), "stages": [int(c) for c in grids.cum],
        "nearest_match": match, "nearest_same_position": same_pos,
        "sample_saving_pct": 100 * (1 - mem.sum().item() / fm.sum().item()),
        "fm_bits_per_row": fm.mean().item(),
        "logit_mean": logits.mean().item(), "logit_max": logits.max().item(),
        "width_steps_mean": widths.mean().item(),
        "logit_bias": bias.detach().mean().item(), "d_bits_d_logit_bias_mean": bias.grad.mean().item(),
        "d_bits_d_logit_bias_min": bias.grad.min().item(), "d_bits_d_logit_bias_max": bias.grad.max().item(),
        "beta": head.beta.detach().tolist(),
    }
    bias.grad = None
    bias.requires_grad_(False)
    print(s, json.dumps(out[s]), flush=True)
    del grids, r, feats, comps, ys
    torch.cuda.empty_cache()
out["seconds"] = round(time.time() - t0, 1)
out["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
print(json.dumps({k: out[k] for k in ("seconds", "peak_gib")}))
json.dump(out, open(ckpt.replace("/", "_").strip("_") + ".feq_probe.json", "w"), indent=1)
