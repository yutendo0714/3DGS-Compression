"""Descriptive probe of E069's dictionary blocks (docs/experiments/E069_fcgs_dictionary.md; not part of its rules, dev
scenes only, never a test scene). The external review of 12-14 (its problem 5): the effective number of entries of
the mean attention (fcgs_dict.effective_entries, E069's log) does not say whether each query reads a few entries or
many, nor whether the entries matter. Here, for each finished 80,000-step FD and FDr run and each stream, on a fixed
5 % of the coded rows of the first part of the first 5 dev scenes (E069's training-curve scenes; the rows drawn by
fcgs_dict.rows_of with a generator seeded 0, the same rows for every run of a lambda):
  bits        ideal bits of the rows with the run's mixture, and without its extra component (FCGS's retrained
              components only), so the extra component's share on these rows;
  per_query   exp(mean entropy of each (row, head, channel group)'s attention): how many entries one query reads;
  mean_dist   exp(entropy of the attention averaged over every row, head and group) (E069's logged quantity);
  usage       the share of (row, head, group) whose largest weight is each entry: how many entries are the top of
              >= 1 % of the queries, and the share the 8 most used take;
  knockouts   the rows' bits with the 8 most used entries removed (their logits at -inf, the rest renormalised), and
              with 8 entries drawn at random (seed 0), against the run's bits;
  table swap  (FD only) the rows' bits with the learnt table replaced by an N(0, 1) table (seed 0).
Reports in outputs/E069/dict_usage/<lambda>_<arm>_seed<s>.json.

    python -m gsclab.capped --gpu-fraction 0.165 --threads 4 gsclab.probes.fcgs_dict_usage
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn

from ..paths import OUTPUTS

RUNS = OUTPUTS / "E069"
REPORTS = OUTPUTS / "E069" / "dict_usage"
LAMBDAS = ("0.0001", "0.0004", "0.0016")
ARMS = ("FD", "FDr")
SCENES, KEEP, TOP = 5, 0.05, 8
CHUNK = 8192


def read_with(att, x: torch.Tensor, keep: torch.Tensor | None = None, table: torch.Tensor | None = None):
    """fcgs_dict.Attention.forward with an optional entry mask (True = kept) or another table; also its weights."""
    n, w = x.shape
    h, d = att.heads, w // att.heads
    v = att.norm_d(att.table if table is None else table)
    k = att.k(v).view(-1, h, d).transpose(0, 1)
    q = att.q(att.norm_x(x)).view(n, h, d).transpose(0, 1)
    logits = q @ k.transpose(1, 2) * att.scale[:, None, None]
    if keep is not None:
        logits = logits.masked_fill(~keep[None, None, :], float("-inf"))
    a = torch.softmax(logits, -1)
    y = (a @ v.view(-1, h, d).transpose(0, 1)).transpose(0, 1).reshape(n, w)
    return x + att.out(y), a


def extra_with(extra, r: dict, keep=None, table=None, weights: list | None = None):
    """fcgs_dict.Extra.forward through `read_with` (the same values with neither option; tested)."""
    mean, scale, logit = (torch.empty_like(r["x"]) for _ in range(3))
    for j, cols in enumerate(extra.groups):
        q = extra.query(r, j)
        x, a = read_with(extra.read, extra.pre(extra.inp(q)), keep, table)
        if weights is not None:
            weights.append(a)
        y = torch.cat([extra.skip(q), extra.post(x)], -1)
        k = len(cols)
        mean[:, cols] = extra.heads_out["mean"](y)[:, :k]
        scale[:, cols] = nn.functional.softplus(extra.heads_out["scale"](y)[:, :k]) + 1e-6
        logit[:, cols] = extra.heads_out["logit"](y)[:, :k]
    return mean, scale, logit


def bits_with(model, stream: str, r: dict, extra_out=None) -> torch.Tensor:
    """Bits of each row under FCGS's (retrained) components plus `extra_out` (fcgs_dict.row_bits' mixture)."""
    from ..fcgs_dict import fcgs_components
    from ..fcgs_entropy import mixture_bits

    comps = fcgs_components(model, stream, r)
    if extra_out is not None:
        comps.append(extra_out)
    means, scales, logits = ([c[i] for c in comps] for i in range(3))
    return mixture_bits(r["x"], means, scales, logits, r["q"]).sum(-1)


def entropy(a: torch.Tensor) -> torch.Tensor:
    return -(a * torch.log(a.clamp_min(1e-12))).sum(-1)


def chunks(r: dict, size: int = CHUNK):
    """The rows in pieces of `size`, each moved to the GPU (the rows themselves stay where they are)."""
    n = r["x"].shape[0]
    for i in range(0, n, size):
        yield {k: v[i: i + size].cuda() for k, v in r.items()}


@torch.no_grad()
def stream_report(model, stream: str, rows: list[dict], extra, swap: bool) -> dict:
    """The probe's numbers for one stream over the drawn rows of every scene (module docstring)."""
    entries = extra.read.table.shape[0]
    base = none = 0.0
    ent_sum = ent_n = 0.0
    mean_sum = torch.zeros(entries, device="cuda", dtype=torch.float64)
    top = torch.zeros(entries, device="cuda", dtype=torch.float64)
    for r in rows:
        for c in chunks(r):
            weights = []
            base += bits_with(model, stream, c, extra_with(extra, c, weights=weights)).double().sum().item()
            none += bits_with(model, stream, c).double().sum().item()
            for a in weights:                                    # [heads, rows, entries] per channel group
                ent_sum += entropy(a.double()).sum().item()
                ent_n += a.shape[0] * a.shape[1]
                mean_sum += a.double().sum((0, 1))
                top += torch.bincount(a.argmax(-1).flatten(), minlength=entries).double()
    p = mean_sum / mean_sum.sum()
    share = top / top.sum()
    order = torch.argsort(share, descending=True)
    keep_top = torch.ones(entries, dtype=torch.bool, device="cuda")
    keep_top[order[:TOP]] = False
    keep_random = torch.ones(entries, dtype=torch.bool, device="cuda")
    keep_random[torch.randperm(entries, generator=torch.Generator().manual_seed(0))[:TOP].cuda()] = False
    alt = {"knock_top": 0.0, "knock_random": 0.0}
    if swap:
        alt["table_swap"] = 0.0
        table = torch.randn(extra.read.table.shape, generator=torch.Generator().manual_seed(0)).cuda()
    for r in rows:
        for c in chunks(r):
            alt["knock_top"] += bits_with(model, stream, c, extra_with(extra, c, keep=keep_top)).double().sum().item()
            alt["knock_random"] += bits_with(model, stream, c, extra_with(extra, c, keep=keep_random)).double().sum().item()
            if swap:
                alt["table_swap"] += bits_with(model, stream, c, extra_with(extra, c, table=table)).double().sum().item()
    return {"rows": sum(r["x"].shape[0] for r in rows), "bits": base, "bits_without_extra": none,
            "extra_share_pct": 100.0 * (none - base) / none,
            "per_query_entries": math.exp(ent_sum / ent_n), "mean_dist_entries": math.exp(entropy(p).item()),
            "entries_top_1pct": int((share >= 0.01).sum().item()), "top8_share": float(share[order[:TOP]].sum().item()),
            **{f"{k}_pct": 100.0 * (v - base) / base for k, v in alt.items()}}


def runs() -> list[tuple[str, str, int, Path]]:
    out = []
    for lam in LAMBDAS:
        for arm in ARMS:
            for seed in (0, 1):
                ckpt = RUNS / f"lmb{lam}" / f"{arm}_seed{seed}_80k" / "checkpoint.pt"
                if (ckpt.parent / "results.json").exists() and ckpt.exists():
                    out.append((lam, arm, seed, ckpt))
    return out


def report_path(lam: str, arm: str, seed: int) -> Path:
    return REPORTS / f"lmb{lam}_{arm}_seed{seed}.json"


def main(argv=None) -> int:
    from .. import fcgs_bridge as fb
    from ..fcgs_dict import STREAMS, rows_of
    from ..fcgs_entropy import prepare
    from ..fcgs_train import parts_of, scene_id, splits, trained

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", default="", help="runs whose name contains this text (a check)")
    args = parser.parse_args(argv)
    scenes = splits()["dev"][:SCENES]
    for lam, arm, seed, ckpt in runs():
        path = report_path(lam, arm, seed)
        if path.exists() or (args.only and args.only not in f"lmb{lam}_{arm}_seed{seed}"):
            continue
        t0 = time.time()
        cfg = dict(torch.load(ckpt, map_location="cpu", weights_only=False)["cfg"], checkpoint=str(ckpt))
        model, extras = trained(cfg)
        rows = {s: [] for s in STREAMS}
        for ply in scenes:
            xyz, fea, _ = parts_of(ply, device="cpu")
            p = prepare(model, xyz[: fb.STEP].cuda(), fea[: fb.STEP].cuda())
            drawn = rows_of(model, p, KEEP, torch.Generator().manual_seed(0), device="cpu")   # GPU: one chunk at
            # a time (12-14 13:05: five scenes' rows kept on the GPU with the next part's preparation passed 4 GB)
            for s in STREAMS:
                rows[s].append(drawn[s])
            del p
            torch.cuda.empty_cache()
        report = {"run": f"lmb{lam}/{arm}_seed{seed}_80k", "lam": float(lam), "arm": arm, "seed": seed,
                  "scenes": [scene_id(p) for p in scenes], "keep": KEEP,
                  "streams": {s: stream_report(model, s, rows[s], extras[s], swap=arm == "FD") for s in STREAMS}}
        report["seconds"] = round(time.time() - t0)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=1))
        print(f"[dict_usage] lmb{lam} {arm} seed {seed}: {report['seconds']} s", flush=True)
        del model, extras, rows
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
