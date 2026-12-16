"""E084 hand probe (descriptive; not part of any verdict; material for the next form), the streams version of
e084_norm_probe.py (12-16 04:35): for one stream S (argument 4: fea, feq or geo), does normalising the head's input y_j
row by row (layer norm without affine parameters) change how fast and how far its memory learns?
(e084_norm_probe.py answered this for feq; this asks it for fea and geo, where the registered form already learns.)

Two S heads of arm M's form with the same initial weights (E084's seed for S: 17 x the stream's index), trained on
the same batches:
  raw   the registered form (y_j as FM gives it),
  norm  the same head reading layer_norm(y_j) (query, width and logit heads alike).
Training as E084's (Adam 1e-4, batch 16,384 Gaussians, pieces of 2,048 rows) but for S only, at a constant learning
rate, with each head's gradient clipped to norm 1 on its own, on a fixed buffer of PARTS training parts (no refresh)
for STEPS steps. Every 25 steps: the batch's S saving against FM. At the end: the S saving on all S rows of the
first ROWS Gaussians of dev's first scene's first part (ideal bits), the memory logits and widths.
Usage: python e084_norm_streams_probe.py [steps] [parts] [rows] [stream]
"""
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.set_num_threads(4)
torch.cuda.set_per_process_memory_fraction(3.5 / 23.9)  # 12-16 04:15: 3.5 GB is the room (E084 M: buffer 3.25 GiB, steps 3.50 GiB)

from gsclab import fcgs_memory_train as T                        # noqa: E402
from gsclab.fcgs_dict import _rows, _stream_tensors              # noqa: E402
from gsclab.fcgs_entropy import Grids, prepare                    # noqa: E402
from gsclab.fcgs_memory import MemoryHead, Positions, candidate_features     # noqa: E402
from gsclab.fcgs_train import parts_of, splits                    # noqa: E402

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 600
PARTS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
ROWS = int(sys.argv[3]) if len(sys.argv) > 3 else 200000
S = sys.argv[4] if len(sys.argv) > 4 else "fea"
from gsclab.fcgs_dict import STREAMS  # noqa: E402
assert S in STREAMS, S
t0 = time.time()
cfg = T.load_config("/workspace/3DGS-Compression/configs/fcgs/e084.yaml", ["arm=M", "seed=0"])


class NormHead(MemoryHead):
    def _forward(self, ys, feats, q):
        return super()._forward([F.layer_norm(y, y.shape[-1:]) for y in ys], feats, q)


def make(cls):
    # heads_of's head for S: seed = 1000 * seed + 17 * index (seed 0)
    return cls(S, "memory", k=cfg["candidates"], components=cfg["components"], width=cfg["width"],
               key_dim=cfg["key_dim"], heads=cfg["heads"], seed=17 * STREAMS.index(S), content=False).cuda()


model, extras = T.base(0)
heads = {"raw": make(MemoryHead), "norm": make(NormHead)}
assert all(torch.equal(a, b) for a, b in zip(heads["raw"].parameters(), heads["norm"].parameters()))
opts = {k: torch.optim.Adam(h.parameters(), lr=cfg["lr"]) for k, h in heads.items()}
buffer = T.MemoryBuffer(splits()["train"], PARTS, 0, cfg["keep"], "M", cfg["candidates"])
while len(buffer.parts) < PARTS:
    buffer.refresh(model, extras)
buffer.start(cfg["batch"], torch.Generator().manual_seed(0), pin=False)  # 12-16 05:01: not pinned (nvidia-smi stalled 04:53-04:58 during the geo run)
print(f"buffer of {PARTS} parts ready: {time.time() - t0:.0f} s", flush=True)
chunk = cfg["train_chunk"]
log = []
for step in range(1, STEPS + 1):
    rows, gaussians = buffer.next()
    rb = rows[S]
    n = rb["x"].shape[0]
    r_all = T.rows_of(rb, slice(0, n), "cuda")
    comps_all, ys_all = T.base_components(model, extras[S], S, r_all)
    sums = torch.zeros(3, dtype=torch.float64, device="cuda")       # raw, norm, FM
    for name, h in heads.items():
        opts[name].zero_grad(set_to_none=True)
        for a in range(0, n, chunk):
            sl = slice(a, min(a + chunk, n))
            r = {k: v[sl] for k, v in r_all.items()}
            base = ([tuple(t[sl] for t in c) for c in comps_all], [y[sl] for y in ys_all])
            b = T.rows_bits(model, extras[S], h, S, r, T.feats_of(rb, sl, "cuda"), base=base).sum() / gaussians
            b.backward()
            sums[0 if name == "raw" else 1] += b.detach().double()
            if name == "raw" and step % 25 == 0:
                with torch.no_grad():
                    sums[2] += T.rows_bits(model, extras[S], h, S, r, None, memory=False, base=base).double().sum() / gaussians
        torch.nn.utils.clip_grad_norm_(h.parameters(), cfg["clip"])
        opts[name].step()
    if step % 25 == 0:
        raw, norm, fm = sums.cpu().tolist()
        rec = {"step": step, "seconds": round(time.time() - t0), "saving_raw_pct": 100 * (1 - raw / fm),
               "saving_norm_pct": 100 * (1 - norm / fm),
               "logit_bias_raw": heads["raw"].logit_head[-1].bias.mean().item(),
               "logit_bias_norm": heads["norm"].logit_head[-1].bias.mean().item()}
        log.append(rec)
        print(json.dumps(rec), flush=True)
buffer.close()
del buffer
torch.cuda.empty_cache()
# the dev part: every S row of the first ROWS Gaussians, ideal bits with each head and FM's own
ply = splits()["dev"][0]
xyz, fea, _ = parts_of(ply, device="cpu")
p = prepare(model, xyz[:ROWS].cuda(), fea[:ROWS].cuda())
grids = Grids(model, p, S)
pos = Positions(grids.xyz, grids.cum)
nrows = grids.n
found = pos.near(np.arange(nrows), cfg["candidates"])
_, x_all, q_all = _stream_tensors(p, S)
q = torch.ones(x_all.shape[1], device=x_all.device) if q_all is None else q_all[0].float()  # fea: q = 1 (as fcgs_memory_train)
totals = {"raw": 0.0, "norm": 0.0, "fm": 0.0}
logits = {"raw": [], "norm": []}
widths = {"raw": [], "norm": []}
with torch.no_grad():
    for a in range(0, nrows, 1024):  # 1,024-row pieces (fea: 256 channels x 64 candidates)
        take = np.arange(a, min(a + 1024, nrows))
        idx = torch.as_tensor(take, device=grids.xyz.device)
        r = _rows(p, S, grids, idx, grids.context(idx))
        r = {k: v.float() if k in ("x", "q") else v for k, v in r.items()}
        sub = {k: v[take] for k, v in found.items()}
        feats = candidate_features(x_all.float(), q, sub, pos.offsets(take, sub), "cuda")
        comps, ys = T.base_components(model, extras[S], S, r)
        totals["fm"] += T.rows_bits(model, extras[S], heads["raw"], S, r, None, memory=False, base=(comps, ys)).double().sum().item()
        for name, h in heads.items():
            h.eval()
            totals[name] += T.rows_bits(model, extras[S], h, S, r, feats, base=(comps, ys)).double().sum().item()
            parts = h(ys, feats, r["q"][0])
            v = feats["valid"]
            logits[name].append(torch.cat([t[2][v].flatten() for t in parts]).float().cpu())
            widths[name].append(torch.cat([(t[1][v] / r["q"][0][h.slices[j]]).flatten() for j, t in enumerate(parts)]).float().cpu())
out = {"stream": S, "steps": STEPS, "parts": PARTS, "rows": ROWS, "dev_rows": nrows, "train_log": log,
       "dev_saving_raw_pct": 100 * (1 - totals["raw"] / totals["fm"]),
       "dev_saving_norm_pct": 100 * (1 - totals["norm"] / totals["fm"])}
json.dump(out, open(f"e084_norm_streams_probe_{S}.json", "w"), indent=1)   # 12-16 05:18: the bits first
print(json.dumps({k: v for k, v in out.items() if k != "train_log"}), flush=True)
for name in heads:   # numpy: torch.quantile refuses more than 2^24 values (fea's logits, 12-16 05:16)
    lg, wd = torch.cat(logits[name]).numpy(), torch.cat(widths[name]).numpy()
    out[f"dev_logit_{name}"] = {"mean": float(lg.mean()), "p90": float(np.percentile(lg, 90)), "max": float(lg.max())}
    out[f"dev_width_steps_{name}"] = {"median": float(np.median(wd))}
out["seconds"] = round(time.time() - t0)
out["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
print(json.dumps({k: v for k, v in out.items() if k != "train_log"}), flush=True)
json.dump(out, open(f"e084_norm_streams_probe_{S}.json", "w"), indent=1)
