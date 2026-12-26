"""E091 hand probe 5 (descriptive; E091's criteria are unchanged): is the 64 nearest rows' reach enough for the source, or do rows
from anywhere in the part, found by the row's own symbols decoded so far, say more?

On E091's rows of dev's first parts, over the head EPA of probe 3 (frozen). Before block b (b >= 1) a row's prefix is its live
channels decoded so far. Every row of the earlier stages is compared with it, D_k = sum over the prefix of min((x - X_k)^2 / s_c^2,
9), s_c the median over the part of FM's sig; the 16 rows with the smallest D_k give

    G_c(x) = sum_k u_k N(x; X_kc, (kappa_c h_c)^2),   u prop. to exp(-T D_k / 2),    P' = (1 - B) P_EPA + B G,
    logit B = b0_c + b1 log(1 + D_1 / |prefix|) + b2 log |prefix| + b3 log(1 + (D_16 - D_1) / 2)

  far    the 16 of all the rows of the earlier stages
  near   the control: the 16 of the row's 64 nearest ones, by the same D
  both   both components (a softmax of three)

T, kappa_c and the b's are learnt on half of the scenes and measured on the other half, both ways (400 steps, all rows of 3 scenes a
step). Points: percent of FM's bits of the drawn rows with a memory.

Usage (PYTHONPATH src): python e091_scene_match_probe.py cap_gb rows_dir readers.pt cache_dir out.json [scenes [streams]]
"""
import json
import math
import sys
import time
from pathlib import Path

import torch

from gsclab import fcgs_error_train as ET
from gsclab.fcgs_combined_reader import CombinedReader
from gsclab.fcgs_error_memory import FLOOR, STREAMS, bin_mass, unpack

K, CAP = 16, 9.0


def row_ids(rows_dir: Path, mark: Path, item: dict) -> dict:
    """The rows of part 0 that the file of a dev scene keeps (fcgs_error_train.drawn_rows' draws)."""
    count = json.loads(mark.read_text())["parts"]
    _, generator = ET.draw_of(0, mark.stem, count)
    return {s: torch.randperm(item[s]["part_rows"], generator=generator)[: item[s]["drawn"]].sort().values for s in STREAMS}


@torch.no_grad()
def smallest(xq, bank, scale, order, limit: int, k: int):
    """Per block b >= 1 the k rows of bank[:limit] with the smallest D over the channels before it: (D, index) [n, blocks - 1, k]."""
    n, blocks = len(xq), len(order.here)
    D = torch.zeros(n, limit, device=xq.device)
    dist, index = [], []
    channels = torch.arange(xq.shape[1], device=xq.device)
    for b in range(blocks):
        if b:
            d, i = torch.topk(D, k, dim=1, largest=False)
            dist.append(d)
            index.append(i)
        if b < blocks - 1:
            for c in channels[order.here[b]].tolist():
                gap = (xq[:, c, None] - bank[None, :limit, c]).float() / scale[c]
                D += (gap * gap).clamp_(max=CAP)
    return torch.stack(dist, 1), torch.stack(index, 1)


@torch.no_grad()
def scene_rows(reader, item, cache, ids, stream) -> dict:
    v, order = item[stream], reader.by_block
    x_all, cum = v["x"], cache["cum"]
    rows = ids[ids >= cum[1]]
    assert len(rows) == len(x_all) and cache["part_rows"] == v["part_rows"]
    early = rows < cum[3]
    assert torch.equal(cache["X"][rows[early]], x_all[early]), "the rows are not the file's"
    bank = cache["X"].cuda().half() if cache["X"].abs().max() < 2048 else cache["X"].cuda().float()
    scale = torch.exp(cache["LS"]).median(0).values.cuda()
    out = {k: [] for k in ("p", "p_fm", "h", "far_d", "far_v", "near_d", "near_v", "far_is_near")}
    stage = v["f"]["stage"].long()
    for g in (1, 2, 3):
        mine = (stage == g).nonzero()[:, 0]
        step = max(8, min(512, int(4e7 // cum[g])))
        for i in range(0, len(mine), step):
            at = mine[i: i + step]
            f, x = unpack({k: t[at] for k, t in v["f"].items()}, "cuda"), x_all[at].cuda().float()
            means, scales, probs = reader(f, x)
            out["p"].append((probs * bin_mass(x[..., None], means, scales)).sum(-1).clamp_min(FLOOR))
            out["p_fm"].append((f["lw"].exp() * bin_mass(x[..., None], f["m"], f["ls"].exp())).sum(-1).clamp_min(FLOOR))
            out["h"].append(f["h"])
            d, idx = smallest(x, bank, scale, order, cum[g], K)                                       # [n, B - 1, K]
            out["far_d"].append(d)
            out["far_v"].append(bank[idx].float())                                                   # [n, B - 1, K, C]
            # the same score over the 64 nearest
            gap = ((x[:, None] - f["v"]) / scale).square().clamp(max=CAP)                             # [n, 64, C]
            D = (gap @ order.before.T)[:, :, 1:].transpose(1, 2)                                     # [n, B - 1, 64]
            d2, near = torch.topk(D, K, dim=-1, largest=False)
            out["near_d"].append(d2)
            out["near_v"].append(torch.stack([f["v"][torch.arange(len(at), device=x.device)[:, None], near[:, b]] for b in range(near.shape[1])], 1))
            out["far_is_near"].append((d[..., 0] >= d2[..., 0] - 1e-3).float())
            # only what each block's channels read is kept: [n, C, K]
            of = order.of
            for kind in ("far", "near"):
                val = out[f"{kind}_v"].pop()
                ch = torch.arange(len(of), device=x.device)
                picked = torch.stack([val[:, max(int(of[c]) - 1, 0), :, c] for c in ch.tolist()], 1)          # block 0: a placeholder
                out[f"{kind}_v"].append(picked.to(torch.int16).cpu())
                out[f"{kind}_d"].append(out[f"{kind}_d"].pop().half().cpu())
            for k in ("p", "p_fm", "h", "far_is_near"):
                out[k].append(out[k].pop().cpu())
    res = {k: torch.cat(t) for k, t in out.items()}
    res["x"] = torch.cat([x_all[(stage == g)] for g in (1, 2, 3)])
    return res


class Extra(torch.nn.Module):
    """The constants of the added components ("far", "near" or both)."""

    def __init__(self, kinds, channels):
        super().__init__()
        self.kinds = kinds
        self.b0 = torch.nn.Parameter(torch.full((len(kinds), channels), -3.0))
        self.b = torch.nn.Parameter(torch.zeros(len(kinds), 3))
        self.t = torch.nn.Parameter(torch.zeros(len(kinds)))
        self.kappa = torch.nn.Parameter(torch.zeros(len(kinds), channels))

    def forward(self, r, of, before):
        """[n, C'] bits of the channels past block 0 (`of`: each one's block)."""
        live = of > 0
        size = before.sum(-1)[of[live]]                                                              # the prefix's length
        logits, parts = [], []
        for q, kind in enumerate(self.kinds):
            d = r[f"{kind}_d"][:, of[live] - 1].float()                                              # [n, C', K]
            u = torch.softmax(-0.5 * torch.exp(self.t[q]) * (d - d[..., :1]), -1)
            s = r["h"][:, live] * torch.exp(self.kappa[q, live])
            parts.append((u * bin_mass(r["x"][:, live, None].float(), r[f"{kind}_v"][:, live].float(), s[..., None])).sum(-1))
            logits.append(self.b0[q, live] + self.b[q, 0] * torch.log1p(d[..., 0] / size) + self.b[q, 1] * torch.log(size)
                          + self.b[q, 2] * torch.log1p((d[..., -1] - d[..., 0]) / 2))
        w = torch.softmax(torch.stack([torch.zeros_like(logits[0]), *logits], -1), -1)
        p = w[..., 0] * r["p"][:, live] + sum(w[..., 1 + q] * parts[q] for q in range(len(parts)))
        return -torch.log2(p.clamp_min(FLOOR))


def fitted(rows: dict, train: list, kinds, of, before, steps=400) -> Extra:
    model = Extra(kinds, len(of)).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 1e-3)
    g = torch.Generator().manual_seed(0)
    for _ in range(steps):
        loss, n = 0, 0
        for i in torch.randperm(len(train), generator=g)[:3].tolist():
            r = rows[train[i]]
            at = torch.randint(len(r["x"]), (1024,), generator=g)
            b = model({k: v[at].cuda() for k, v in r.items()}, of, before)
            loss, n = loss + b.sum(), n + b.shape[0]
        opt.zero_grad()
        (loss / n).backward()
        opt.step()
        schedule.step()
    return model


def main():
    cap, rows_dir, state, cache_dir, out = float(sys.argv[1]), Path(sys.argv[2]), torch.load(sys.argv[3], weights_only=True), Path(sys.argv[4]), sys.argv[5]
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    marks = sorted(rows_dir.glob("seed0/dev/*.done"))[: int(sys.argv[6]) if len(sys.argv) > 6 else None]
    streams = sys.argv[7].split(",") if len(sys.argv) > 7 else list(STREAMS)
    res, t0 = {"scenes": [m.stem for m in marks], "streams": {}}, time.time()
    for s in streams:
        reader = CombinedReader(s, "net", True, True, seed=STREAMS.index(s), past=True).cuda().eval()
        reader.load_state_dict(state["EPA"][s])
        reader.requires_grad_(False)
        rows, sizes = {}, {}
        for m in marks:
            item = torch.load(m.parent / json.loads(m.read_text())["files"][0], weights_only=True, map_location="cpu")
            cache = torch.load(cache_dir / f"{m.stem[:12]}_{s}.pt", weights_only=False, map_location="cpu")
            rows[m.stem] = scene_rows(reader, item, cache, row_ids(rows_dir, m, item)[s], s)
            sizes[m.stem] = item[s]["part_rows"] / item[s]["drawn"]
            del item, cache
            torch.cuda.empty_cache()
        print(f"{s}: searched, {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
        of, before, ids = reader.by_block.of, reader.by_block.before, [m.stem for m in marks]
        got = {i: {"fm": float(-torch.log2(r["p_fm"]).double().sum()), "epa": float(-torch.log2(r["p"]).double().sum()), "rows": len(r["x"]),
                   "scale": sizes[i], "far_is_near": r["far_is_near"].mean(0).tolist()} for i, r in rows.items()}
        for name, kinds in (("near", ("near",)), ("far", ("far",)), ("both", ("near", "far"))):
            for half in (0, 1):
                model = fitted(rows, [i for k, i in enumerate(ids) if k % 2 != half], kinds, of, before)
                with torch.no_grad():
                    for i in ids[half::2]:
                        r, bits, base = rows[i], 0.0, -torch.log2(rows[i]["p"][:, (of > 0).cpu()]).double()
                        blocks = torch.zeros(len(before), dtype=torch.float64)
                        for a in range(0, len(r["x"]), 2048):
                            b = model({k: v[a: a + 2048].cuda() for k, v in r.items()}, of, before).double().cpu()
                            blocks.index_add_(0, of[of > 0].cpu(), (base[a: a + 2048] - b).sum(0))
                        got[i][name], got[i][f"{name}_by_block"] = float(blocks.sum()), blocks.tolist()
                res.setdefault("constants", {})[f"{s}/{name}/{half}"] = {k: v.tolist() for k, v in model.state_dict().items() if k in ("b", "t")}
        res["streams"][s] = got
        json.dump(res, open(out, "w"))
        for name in ("near", "far", "both"):
            v = [100 * g[name] / g["fm"] for g in got.values()]
            mean = sum(v) / len(v)
            se = (sum((a - mean) ** 2 for a in v) / max(len(v) - 1, 1) / len(v)) ** 0.5
            print(f"{s} {name}: {mean:+.3f} +- {se:.3f} % of FM's bits less than EPA ({sum(a > 0 for a in v)}/{len(v)}), {time.time() - t0:.0f} s", flush=True)
    print(f"done, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
