"""Bottom-up look at FCGS's attribute probability model (docs/RESEARCH_PLAN.md §7, 2026-12-08 09:45; descriptive,
not a pre-registered test): which information that the decoder has does FCGS's mixture leave unused? On training
scenes only (never a dev or test scene), lambda fixed, FCGS's components unchanged, one small extra mixture
component (an MLP, `Comp`) is fitted on a random half of a part's rows and measured on the other half (held) and on
the other scene's part (cross). Bits are the mixture's ideal bits (fcgs_entropy.mixture_bits).

Arms:
  noG   input [spatial context, hyperprior] (what FCGS's own components read), every channel at once
  G     the same plus 24 features of the decoded positions (`geometry`)
  CC3   geo only: groups opacity | scale | rotation; a group also reads the decoded earlier groups of its row
  CC8   geo only: one channel at a time; a channel also reads the decoded earlier channels of its row
FCGS codes geo's 8 channels at once, with no channel context (fea and feq have one; the extra component here does
not use theirs: noG and G predict every channel from the row's context only).

    python -m gsclab.capped --gpu-fraction 0.165 --threads 2 gsclab.probes.fcgs_headroom <out.json> \\
        --lam 4e-4 --steps 1500 --gate -8 --streams geo feq --arms noG G
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

CH = 32768
GROUPS = {"noG": None, "G": None, "CC3": [[0], [1, 2, 3], [4, 5, 6, 7]], "CC8": [[c] for c in range(8)]}


def geometry(xyz: torch.Tensor, threads: int = 2) -> torch.Tensor:
    """24 features of every Gaussian of a part from the decoded positions only (world units), standardised over
    the part, on the CPU: log distances to the 1st, 4th and 16th neighbour; log mean squared distance to the 3
    nearest (3DGS's initial scale); the 16 nearest's covariance (3 log eigenvalues; n n^T of the normal and of the
    main direction, 6 + 6, sign-free); log counts of Gaussians in its cell at 5 resolutions of the bounding box."""
    from scipy.spatial import cKDTree
    pts = xyz.double().cpu().numpy()
    dist, idx = cKDTree(pts).query(pts, k=17, workers=threads)
    dist, idx = torch.from_numpy(dist[:, 1:]).float(), torch.from_numpy(idx[:, 1:])
    feats = [dist[:, [0, 3, 15]].clamp_min(1e-12).log(),
             (dist[:, :3] ** 2).mean(1, keepdim=True).clamp_min(1e-24).log()]
    nb = torch.from_numpy(pts).float()[idx]
    nb = nb - nb.mean(1, keepdim=True)
    evals, evecs = torch.linalg.eigh(nb.transpose(1, 2) @ nb / 16)            # ascending
    feats.append(evals.clamp_min(1e-24).log())
    iu = torch.triu_indices(3, 3)
    for v in (evecs[:, :, 0], evecs[:, :, 2]):
        feats.append((v[:, :, None] * v[:, None, :])[:, iu[0], iu[1]])
    cpu = xyz.float().cpu()
    lo, hi = cpu.min(0).values, cpu.max(0).values
    unit = ((cpu - lo) / (hi - lo).clamp_min(1e-9)).clamp(0, 1 - 1e-7)
    for res in (64, 256, 1024, 4096, 16384):
        cell = (unit * res).long()
        key = (cell[:, 0] * res + cell[:, 1]) * res + cell[:, 2]
        _, inv, counts = torch.unique(key, return_inverse=True, return_counts=True)
        feats.append(counts[inv].float().log()[:, None])
    g = torch.cat(feats, -1)
    return (g - g.mean(0)) / (g.std(0) + 1e-6)


def stream_rows_cpu(model, p: dict, stream: str) -> dict:
    """Every coded row of a stream (spatial context, hyperprior, symbols, steps) on the CPU, group by group (as
    fcgs_dict.stream_bits reads them)."""
    from ..fcgs_dict import _rows
    from ..fcgs_entropy import CHUNK, Grids
    grids = Grids(model, p, stream)
    pieces = []
    for g in range(4):
        lo, hi = grids.cum[g], grids.cum[g + 1]
        if hi <= lo:
            continue
        built = grids.build(g) if g > 0 else None
        for i in range(lo, hi, CHUNK):
            rows = torch.arange(i, min(i + CHUNK, hi), device=grids.xyz.device)
            ctx = (grids.read(built, grids.xyz[rows]) if built is not None
                   else grids.xyz.new_zeros(len(rows), 12 * grids.width))
            r = _rows(p, stream, grids, rows, torch.cat([ctx, grids.freq[rows]], -1))
            pieces.append({k: v.float().cpu() for k, v in r.items()})
        del built
        torch.cuda.empty_cache()
    return {k: torch.cat([q[k] for q in pieces]) for k in pieces[0]}


class Comp(nn.Module):
    """(mean, scale, logit) for every channel from an input vector; the gate starts at `gate` (FCGS's mixture
    nearly unchanged at the start)."""

    def __init__(self, in_dim: int, channels: int, gate: float, width: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, width), nn.GELU())
        self.mean, self.scale, self.logit = (nn.Linear(width, channels) for _ in range(3))
        nn.init.constant_(self.logit.bias, gate)
        nn.init.zeros_(self.logit.weight)

    def forward(self, z):
        h = self.net(z)
        return self.mean(h), nn.functional.softplus(self.scale(h)) + 1e-6, self.logit(h)


class Extra(nn.Module):
    """The extra component of one arm: one network; with channel groups, it is run once per group with the row's
    earlier groups' symbols (others zero) and the group's one-hot."""

    def __init__(self, arm: str, base_dim: int, channels: int, gate: float):
        super().__init__()
        self.arm, self.groups = arm, GROUPS[arm]
        extra = (channels + len(self.groups)) if self.groups else 0
        self.net = Comp(base_dim + extra, channels, gate)

    def base(self, r):
        return torch.cat([r["ctx"], r["hyper"]] + ([r["g"]] if self.arm == "G" else []), -1)

    def forward(self, r):
        z = self.base(r)
        if not self.groups:
            return self.net(z)
        n = z.shape[0]
        mean, scale, logit = (torch.empty_like(r["x"]) for _ in range(3))
        for j, cols in enumerate(self.groups):
            prefix = torch.zeros_like(r["x"])
            for g in self.groups[:j]:
                prefix[:, g] = r["x"][:, g]
            onehot = z.new_zeros(n, len(self.groups))
            onehot[:, j] = 1
            m, s, lg = self.net(torch.cat([z, prefix, onehot], -1))
            mean[:, cols], scale[:, cols], logit[:, cols] = m[:, cols], s[:, cols], lg[:, cols]
        return mean, scale, logit


def channel_bits(model, stream: str, r: dict, extra: nn.Module | None) -> torch.Tensor:
    """[rows, channels] ideal bits under FCGS's mixture (plus the extra component if given)."""
    from ..fcgs_dict import fcgs_components
    from ..fcgs_entropy import mixture_bits
    comps = fcgs_components(model, stream, r)
    if extra is not None:
        comps.append(extra(r))
    means, scales, logits = ([c[i] for c in comps] for i in range(3))
    return mixture_bits(r["x"], means, scales, logits, r["q"])


def take(r: dict, idx: torch.Tensor) -> dict:
    return {k: v[idx].cuda(non_blocking=True) for k, v in r.items()}


def total(model, stream, r, idx, extra) -> torch.Tensor:
    out = None
    with torch.no_grad():
        for i in range(0, len(idx), CH):
            b = channel_bits(model, stream, take(r, idx[i:i + CH]), extra).double().sum(0).cpu()
            out = b if out is None else out + b
    return out


def load(model, ply: Path, streams: list[str]) -> dict:
    """The first part of a scene: each stream's rows on the CPU, with the geometry features of its Gaussians."""
    from .. import fcgs_bridge as fb
    from ..fcgs_entropy import prepare
    from ..fcgs_train import parts_of
    xyz, fea, _ = parts_of(ply, device="cpu")
    p = prepare(model, xyz[: fb.STEP].cuda(), fea[: fb.STEP].cuda())
    torch.manual_seed(1)                                         # prepare()'s permutation of the sorted positions
    world = p["xyz_sorted"][torch.randperm(p["n"]).to(p["xyz_sorted"].device)]
    _, check, _ = fb.fcgs().normalize_xyz(world, K=model.norm_radius)
    assert torch.equal(check, p["norm_xyz"]), "prepare()'s permutation not reproduced"
    g = geometry(world)
    sel = {"geo": None, "feq": p["mask_feq"].cpu(), "fea": p["mask_fea"].cpu()}
    rows = {}
    for s in streams:
        rows[s] = stream_rows_cpu(model, p, s)
        rows[s]["g"] = g if sel[s] is None else g[sel[s]]
        assert rows[s]["g"].shape[0] == rows[s]["x"].shape[0]
    return {"id": ply.parents[2].name[:12], "rows": rows, "gaussians": p["n"]}


def main(argv=None) -> int:
    from .. import fcgs_bridge as fb
    from ..fcgs_train import splits
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--lam", type=float, default=4e-4)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--gate", type=float, default=-8.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch", type=int, default=16384)
    parser.add_argument("--streams", nargs="+", default=["geo", "feq"])
    parser.add_argument("--arms", nargs="+", default=["noG", "G"])
    parser.add_argument("--scenes", type=int, default=2, help="the first N training scenes (never dev or test)")
    args = parser.parse_args(argv)
    model = fb.codec(args.lam)
    for prm in model.parameters():
        prm.requires_grad_(False)
    data = [load(model, ply, args.streams) for ply in splits()["train"][: args.scenes]]
    result = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, "runs": {}}
    gen = torch.Generator().manual_seed(0)
    for s in args.streams:
        for di, d in enumerate(data):
            r = d["rows"][s]
            n = r["x"].shape[0]
            perm = torch.randperm(n, generator=gen)
            fit, held = perm[: n // 2], perm[n // 2:]
            base_held = total(model, s, r, held, None)
            others = [o for oi, o in enumerate(data) if oi != di]
            other_base = [total(model, s, o["rows"][s], torch.arange(o["rows"][s]["x"].shape[0]), None)
                          for o in others]
            result["runs"][f"{s}/{d['id']}/F0"] = {"bits_per_row_per_channel": (base_held / len(held)).tolist()}
            for arm in args.arms:
                if GROUPS[arm] is not None and s != "geo":
                    continue
                torch.manual_seed(1)
                extra = Extra(arm, r["ctx"].shape[1] + r["hyper"].shape[1] + (r["g"].shape[1] if arm == "G" else 0),
                              r["x"].shape[1], args.gate).cuda()
                opt = torch.optim.Adam(extra.parameters(), lr=args.lr)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * 0.01)
                t0 = time.time()
                for _ in range(args.steps):
                    idx = fit[torch.randint(len(fit), (args.batch,), generator=gen)]
                    loss = channel_bits(model, s, take(r, idx), extra).sum(-1).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    sched.step()
                extra.eval()
                own = total(model, s, r, held, extra)
                cross = [total(model, s, o["rows"][s], torch.arange(o["rows"][s]["x"].shape[0]), extra) for o in others]
                with torch.no_grad():
                    from ..fcgs_dict import fcgs_components
                    rr = take(r, held[:CH])
                    logits = torch.stack([c[2] for c in fcgs_components(model, s, rr)] + [extra(rr)[2]], -1)
                    weight = torch.softmax(logits, -1)[..., -1].mean(0)
                key = f"{s}/{d['id']}/{arm}"
                result["runs"][key] = {
                    "held_saving_pct": float(100 * (base_held.sum() - own.sum()) / base_held.sum()),
                    "cross_saving_pct": [float(100 * (b.sum() - c.sum()) / b.sum()) for b, c in zip(other_base, cross)],
                    "held_saving_pct_per_channel": (100 * (base_held - own) / base_held).tolist(),
                    "extra_weight_mean": float(weight.mean()), "extra_weight_per_channel": weight.tolist(),
                    "rows": n, "seconds": round(time.time() - t0)}
                v = result["runs"][key]
                print(f"{key}: held {v['held_saving_pct']:+.3f}%  cross {[round(c, 3) for c in v['cross_saving_pct']]}  "
                      f"weight {v['extra_weight_mean']:.3f}  {v['seconds']} s", flush=True)
                args.out.write_text(json.dumps(result, indent=1))
                del extra, opt
                torch.cuda.empty_cache()
    args.out.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
