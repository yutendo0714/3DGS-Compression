"""E084 hand probe (descriptive, not part of any verdict): do the training path's candidate features (kept_part ->
gather -> feats_of, as the MemoryBuffer makes them) equal the evaluation path's (Positions.near ->
candidate_features) on the same rows of dev's first part, per stream? And the gradient of the bits with respect to
each stream's memory-logit bias on the training path's rows (negative: raising the memory weight lowers the bits).
Usage: python e084_path_probe.py <checkpoint.pt> [keep]
"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.set_num_threads(4)
torch.cuda.set_per_process_memory_fraction(4.5 / 23.9)

from gsclab import fcgs_bridge as fb                              # noqa: E402
from gsclab import fcgs_memory_train as T                         # noqa: E402
from gsclab.fcgs_dict import STREAMS, _stream_tensors             # noqa: E402
from gsclab.fcgs_entropy import Grids, prepare                    # noqa: E402
from gsclab.fcgs_memory import Positions, candidate_features      # noqa: E402
from gsclab.fcgs_train import parts_of, splits                    # noqa: E402

ckpt = sys.argv[1]
keep = float(sys.argv[2]) if len(sys.argv) > 2 else 0.02
t0 = time.time()
cfg = T.load_config("/workspace/3DGS-Compression/configs/fcgs/e084.yaml", ["arm=M", "seed=0", f"checkpoint={ckpt}"])
model, extras, heads = T.trained_heads(cfg)
ply = splits()["dev"][0]
xyz, fea, _ = parts_of(ply, device="cpu")
gen = torch.Generator().manual_seed(0)
kp = T.kept_part(model, extras, xyz, fea, 0, keep, gen, "M", cfg["candidates"], None)
torch.cuda.empty_cache()
p = prepare(model, xyz[: fb.STEP].cuda(), fea[: fb.STEP].cuda())
out = {"checkpoint": ckpt, "scene": str(ply), "keep": keep}
for s in STREAMS:
    d = kp[s]
    n = min(d["idx"].shape[0], 2048)
    g = T.gather(d, torch.arange(n))
    g["q"] = d["q"]
    rows = T.rows_of(g, slice(0, n), "cuda")
    ft = T.feats_of(g, slice(0, n), "cuda")
    grids = Grids(model, p, s)
    pos = Positions(grids.xyz, grids.cum)
    idx = d["idx"][:n].numpy()
    found = pos.near(idx, cfg["candidates"])
    _, x_all, q_all = _stream_tensors(p, s)
    q = torch.ones(x_all.shape[1], device=x_all.device) if q_all is None else q_all[0].float()
    fe = candidate_features(x_all.float(), q, found, pos.offsets(idx, found), "cuda")
    cmp = {}
    for k in ("values", "steps", "offsets", "logd", "log_d2_1", "valid", "stage", "gap"):
        a, b = ft[k], fe[k]
        if a.shape != b.shape:
            cmp[k] = f"shape {tuple(a.shape)} vs {tuple(b.shape)}"
            continue
        if a.dtype == torch.bool or not a.is_floating_point():
            cmp[k] = float((a.long() != b.long()).float().mean())
        else:
            cmp[k] = float((a.float() - b.float()).abs().max())
    x_eval = x_all[torch.as_tensor(idx, device=x_all.device)].float()
    cmp["x"] = float((rows["x"].float() - x_eval).abs().max())
    cmp["q"] = float((rows["q"][0].float() - q).abs().max())
    head = heads[s]
    bias = head.logit_head[-1].bias
    bias.requires_grad_(True)
    comps, ys = T.base_components(model, extras[s], s, rows)
    with torch.enable_grad():
        b = T.rows_bits(model, extras[s], head, s, rows, ft, base=(comps, ys))
        b.sum().backward()
    with torch.no_grad():
        fm = T.rows_bits(model, extras[s], head, s, rows, None, memory=False, base=(comps, ys))
    out[s] = {"rows": n, "valid_share": float(ft["valid"].float().mean()), "train_vs_eval": cmp,
              "saving_pct": 100 * (1 - b.sum().item() / fm.sum().item()),
              "d_bits_d_logit_bias_mean": bias.grad.mean().item(),
              "d_bits_d_logit_bias_neg_share": float((bias.grad < 0).float().mean())}
    bias.grad = None
    bias.requires_grad_(False)
    print(s, json.dumps(out[s]), flush=True)
    del grids, rows, ft, fe, comps, ys
    torch.cuda.empty_cache()
out["seconds"] = round(time.time() - t0, 1)
out["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
print(json.dumps({k: out[k] for k in ("seconds", "peak_gib")}))
json.dump(out, open("e084_path_probe.json", "w"), indent=1)
