"""E084 hand probe (an exploration for the next form; descriptive, no reading uses it), 2026-12-16: a memory over
the scene's earlier parts.

FCGS codes a scene in parts of 1M Gaussians (the PLY's order), each on its own. E084's memory gives a row of stage
g >= 1 the 64 nearest rows (in the part's normalised positions) of the part's earlier stages; the rows of stage 0
(a sixth of every part) have none. A decoder that keeps the scene's decoded parts could also offer, to every row of
a later part (k >= 1), the rows of parts 0 .. k-1 (their symbols use the same steps: the model's constants).

With a trained arm's heads as they are (trained with within-part candidates only), on every later part of the 20
dev scenes, per stream and stage, the ideal bits of
  fm      FM alone;
  within  the head with the part's own candidates (the evaluation's path: equal to the describe probe's bits);
  cross   the head with the 64 nearest of (the part's earlier-stage rows) and (the earlier parts' rows of the
          stream), positions in part k's normalised frame (FCGS's normalize_xyz of part k, clamped as for its own
          rows); an earlier part's candidate gets the stage gap 3 (the largest the head saw); a row keeps its stage;
and bank: the share of the 64 candidates that come from earlier parts. The first part of each scene is only
prepared (its rows join the bank). A lower bound on a head trained with such candidates.
Usage (CWD third_party/COSA-GS, PYTHONPATH as gsclab.launch):
    python e084_crosspart_probe.py cap_gb out.json run_dir arm=.. seed=.. steps=..
"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.set_num_threads(2)
CAP, OUT, RUN, OVERRIDES = float(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
CARD = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
torch.cuda.set_per_process_memory_fraction(CAP / CARD)

from scipy.spatial import cKDTree                                 # noqa: E402

from gsclab import fcgs_memory_train as T                        # noqa: E402
from gsclab.fcgs_memory import distance_features, group_bits, group_slices   # noqa: E402
from gsclab.fcgs_train import parts_of, scene_id, splits          # noqa: E402

ROOT = "/workspace/3DGS-Compression"
cfg = T.load_config(f"{ROOT}/configs/fcgs/e084.yaml", OVERRIDES + [f"checkpoint={RUN}/checkpoint.pt"])
arm = cfg["arm"]
if T.ARMS[arm][1] != "near" or T.content_of(arm):
    raise SystemExit("this probe is for M (near candidates, no content keys)")
K = int(cfg["candidates"])
model, extras, heads = T.trained_heads(cfg)
fm_module = T.fb.fcgs()
dev = splits()["dev"]
SUMS = ("fm", "within", "cross", "bank")


def world_order(xyz: torch.Tensor, fea: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The part's positions as prepare() orders its rows (voxel-sorted, then torch.manual_seed(1)'s permutation),
    and normalize_xyz's bounds (lower, upper) for K = model.norm_radius."""
    w, _ = fm_module.sorted_orig_voxels(xyz, fea)
    torch.manual_seed(1)
    order = torch.randperm(w.size(0))
    w = w[order]
    mean, std = torch.mean(w, dim=0, keepdim=True), torch.std(w, dim=0, keepdim=True)   # as normalize_xyz (fp32)
    r = model.norm_radius
    return w.double(), (mean - r * std).double(), (mean + r * std).double()


def cross_features(pos, rows_np: np.ndarray, found: dict, tree, bank_norm: np.ndarray, bank_steps: torch.Tensor,
                   x_all: torch.Tensor, q: torch.Tensor) -> tuple[dict, np.ndarray]:
    """The head's features with the K nearest of the part's earlier-stage rows and the bank; the share from the
    bank per row."""
    n = len(rows_np)
    dev_ = x_all.device
    xyz_rows = pos.xyz[rows_np]
    d_b, i_b = tree.query(xyz_rows, k=K, workers=4)
    d2_w = np.where(found["valid"][:, None], found["d2"], np.inf)
    d2_all = np.concatenate([d2_w, d_b ** 2], 1)
    order = np.argsort(d2_all, axis=1, kind="stable")[:, :K]
    from_bank = order >= K
    idx = np.take_along_axis(np.concatenate([np.maximum(found["i"], 0), i_b], 1), order, 1)
    d2 = np.take_along_axis(d2_all, order, 1)
    gap = np.take_along_axis(np.concatenate([found["gap"], np.full_like(i_b, 3)], 1), order, 1)
    cand = np.where(from_bank[..., None], bank_norm[np.where(from_bank, idx, 0)],
                    pos.xyz[np.where(from_bank, 0, idx)])
    diff = cand - xyz_rows[:, None, :]
    vals = x_all[torch.as_tensor(np.where(from_bank, 0, idx), device=dev_)].float()
    if from_bank.any():
        fb_t = torch.as_tensor(from_bank, device=dev_)
        vals[fb_t] = (bank_steps[torch.as_tensor(idx[from_bank])].float() * q.cpu()).to(dev_)
    valid = torch.ones(n, dtype=torch.bool, device=dev_)
    feats = {"values": vals, "steps": vals / q,
             **distance_features(torch.as_tensor(d2, dtype=torch.float32, device=dev_),
                                 torch.as_tensor(diff, dtype=torch.float32, device=dev_), valid),
             "gap": torch.as_tensor(gap - 1, device=dev_), "valid": valid,
             "stage": torch.as_tensor(found["stage"], device=dev_)}
    return feats, from_bank.mean(1)


@torch.no_grad()
def later_part(extra, head, p: dict, s: str, part_key: str, bank: dict, lower, upper) -> list:
    """Per stage of one later part's stream: rows and the SUMS."""
    grids = T.Grids(model, p, s)
    pos = T.Positions(grids.xyz, grids.cum)
    _, x_all, _ = T._stream_tensors(p, s)
    world = torch.cat(bank["xyz"]).numpy()
    bank_norm = np.clip((world - lower) / (upper - lower), 0.0, 1.0)
    tree = cKDTree(bank_norm)
    bank_steps = torch.cat(bank["steps"])
    out = []
    for g in range(4):
        lo, hi = grids.cum[g], grids.cum[g + 1]
        acc = {k: torch.zeros((), dtype=torch.float64, device=x_all.device) for k in SUMS[:3]}
        share = 0.0
        if hi > lo:
            built = grids.build(g) if g > 0 else None
            for i in range(lo, hi, cfg["eval_chunk"]):
                idx = torch.arange(i, min(i + cfg["eval_chunk"], hi), device=grids.xyz.device)
                ctx = (grids.read(built, grids.xyz[idx]) if built is not None
                       else grids.xyz.new_zeros(len(idx), 12 * grids.width))
                r = T._rows(p, s, grids, idx, torch.cat([ctx, grids.freq[idx]], -1))
                rows_np = idx.cpu().numpy()
                found = T.find(pos, rows_np, arm, K, None)
                q = r["q"][0]
                comps, ys = T.base_components(model, extra, s, r)
                feats = T.candidate_features(x_all, q, found, pos.offsets(rows_np, found), x_all.device, None)
                mem = head(ys, feats, q)
                for j, sl in enumerate(group_slices(s)):
                    sub = [(m[:, sl], sc[:, sl], lg[:, sl]) for m, sc, lg in comps]
                    acc["within"] += group_bits(r["x"][:, sl], r["q"][:, sl], sub, mem[j]).double().sum()
                    acc["fm"] += group_bits(r["x"][:, sl], r["q"][:, sl], sub, None).double().sum()
                del feats, mem
                feats, from_bank = cross_features(pos, rows_np, found, tree, bank_norm, bank_steps, x_all, q)
                share += float(from_bank.sum())
                mem = head(ys, feats, q)
                for j, sl in enumerate(group_slices(s)):
                    sub = [(m[:, sl], sc[:, sl], lg[:, sl]) for m, sc, lg in comps]
                    acc["cross"] += group_bits(r["x"][:, sl], r["q"][:, sl], sub, mem[j]).double().sum()
                del ctx, r, feats, comps, ys, mem, sub
            del built
        out.append({"rows": hi - lo, **{k: v.item() for k, v in acc.items()}, "bank": share})
    return out


def add_to_bank(bank: dict, p: dict, s: str, world: torch.Tensor):
    """The part's rows of stream s (world positions in prepare's order, symbols in steps as int16)."""
    sel = {"fea": p["mask_fea"], "feq": p["mask_feq"], "geo": None}[s]
    w = world if sel is None else world[sel.cpu()]
    _, x_all, q_all = T._stream_tensors(p, s)
    q = torch.ones(x_all.shape[1]) if q_all is None else q_all[0].float().cpu()
    steps = torch.round(x_all.float().cpu() / q)
    if steps.abs().max() > 32767:
        raise ValueError(f"{s}: steps beyond int16")
    bank["xyz"].append(w.cpu())
    bank["steps"].append(steps.to(torch.int16))


result = {"run": RUN, "overrides": OVERRIDES, "arm": arm, "cap_gib": CAP, "scenes": {}}
t0 = time.time()
for ply in dev:
    sid = scene_id(ply)
    xyz, fea, count = parts_of(ply, device="cpu")
    if count < 2:
        continue
    banks = {s: {"xyz": [], "steps": []} for s in T.STREAMS}
    parts = {}
    for k in range(count):
        t1 = time.time()
        rows = slice(k * T.fb.STEP, (k + 1) * T.fb.STEP)
        torch.cuda.reset_peak_memory_stats()
        world, lower, upper = world_order(xyz[rows].cuda(), fea[rows].cuda())
        whole = T.parked(T.prepare(model, xyz[rows].cuda(), fea[rows].cuda()))
        norm = torch.clamp((world - lower) / (upper - lower), 0, 1).float()
        gap = float((norm - whole["norm_xyz"].float()).abs().max())
        if gap > 1e-5:
            raise ValueError(f"{sid[:8]}/{k}: positions not in prepare's order ({gap})")
        torch.cuda.empty_cache()
        if k > 0:
            rec = {"gaussians": whole["n"]}
            for s in T.STREAMS:
                rec[s] = later_part(extras[s], heads[s], T.stream_view(whole, s), s, f"{sid}/{k}", banks[s],
                                    lower.cpu().numpy(), upper.cpu().numpy())
                torch.cuda.empty_cache()
            rec["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
            rec["seconds"] = round(time.time() - t1)
            parts[k] = rec
            print(sid[:8], k, rec["seconds"], "s", rec["peak_gib"], "GiB",
                  {s: [round(100 * (1 - sum(st[a] for st in rec[s]) / sum(st["fm"] for st in rec[s])), 3)
                       for a in ("within", "cross")] for s in T.STREAMS}, flush=True)
        for s in T.STREAMS:
            add_to_bank(banks[s], whole, s, world.cpu())
        del whole, world
        torch.cuda.empty_cache()
    result["scenes"][sid] = parts
    json.dump(result, open(OUT, "w"))
    del xyz, fea, banks

result["seconds"] = round(time.time() - t0)
json.dump(result, open(OUT, "w"))
print("done", result["seconds"], "s", flush=True)
