"""e103_fit.py for the rows of e103_rows_sets.py: a small network gives back what the coding took from a row's 48 colour coefficients, from the row as it was decoded and from up to three sets of
decoded neighbours (0 the nearest, 1 the nearest of the feq path, 2 the nearest that are at least half as large). An error is that of the colours which the training views see, and counts as much as
it does in their pictures (E103, a look before its note).

    e103_fit_sets.py <rows folder> <out.json> <lambda> <sets: "own", 0, 01, 012, ...> <steps> [<width> [<seed> [<training scenes at most>]]]        needs 5 GB of the card
"""
import json
import os
import sys
import time
from pathlib import Path

import torch
from torch import nn

D, DEGREES = "cuda", ((0, 3), (3, 12), (12, 27), (27, 48))


class Restorer(nn.Module):
    """Everything in units of the training rows' spread (`mean`, `std` [56]; `error` [2, 48]: that of what the coding took, by path). sets: which sets of neighbours it reads. masked: it is not
    told how far the rows of the other sets lie either (the networks before 2026-12-28 23:30 were, whatever they read)."""

    def __init__(self, mean, std, error, step: float, sets: str, width: int = 256, heads: int = 8, masked: bool = False):
        super().__init__()
        self.masked = masked
        for k, v in (("mean", mean), ("std", std), ("error", error)):
            self.register_buffer(k, v)
        self.sets, self.heads, self.step = [int(c) for c in sets] if sets != "own" else [], heads, step
        w = width
        self.own = nn.Sequential(nn.Linear(57 + 3, w), nn.GELU(), nn.Linear(w, w), nn.GELU())
        if self.sets:
            self.token = nn.Sequential(nn.Linear(48 + 8 + 8 + 1 + 3 + 2 + 3, w), nn.GELU(), nn.Linear(w, w), nn.GELU())
            self.query, self.key, self.value = nn.Linear(w, 16 * heads), nn.Linear(w, 16 * heads), nn.Linear(w, 32 * heads)
            self.none = nn.Parameter(torch.zeros(heads))                # (a head may look away from all of them)
        inner = w + (heads * (48 + 32) if self.sets else 0)
        self.last = nn.Sequential(nn.Linear(inner, 2 * w), nn.GELU(), nn.Linear(2 * w, w), nn.GELU(), nn.Linear(w, 96))
        nn.init.zeros_(self.last[-1].weight)
        nn.init.zeros_(self.last[-1].bias)

    def forward(self, own, fea, dec=None, other=None, off=None, far=None, given: str = "012"):
        """own [n, 56], fea [n] (its path); the neighbours of the sets `given`, one after the other: dec [n, sets * K, 56], other [n, sets * K], off [n, sets * K, 3], far [n, sets * K]. The
        correction [n, 48]."""
        n, x = len(own), (own - self.mean) / self.std
        size = own[:, 49:52].max(1, keepdim=True).values                # (log scale)
        if not self.sets:
            return self.out(self.own(torch.cat([x, fea[:, None].float(), 0 * x[:, :3]], 1)), fea)
        given, K = [int(c) for c in given], far.shape[1] // len(given)
        mean = far.view(n, len(given), K).mean(2).clamp_min(1e-9)
        lie = torch.zeros(n, 3, device=far.device)
        for j, k in enumerate(given):
            if k in self.sets or not self.masked:
                lie[:, k] = ((torch.log(mean[:, j]) - size[:, 0]).clamp(-8, 8) / 4)
        h = self.own(torch.cat([x, fea[:, None].float(), lie], 1))
        read = [j for j, k in enumerate(given) if k in self.sets]
        if len(read) < len(given):
            keep = torch.cat([torch.arange(j * K, (j + 1) * K, device=far.device) for j in read])
            dec, other, off, far = dec[:, keep], other[:, keep], off[:, keep], far[:, keep]
        unit = mean[:, read].repeat_interleave(K, 1)
        kind = nn.functional.one_hot(torch.tensor([given[j] for j in read], device=far.device).repeat_interleave(K), 3).float().expand(n, -1, -1)
        away = (dec[..., :48] - own[:, None, :48]) / self.std[:48]
        geo, geo_own = (dec[..., 48:] - self.mean[48:]) / self.std[48:], x[:, None, 48:]
        t = self.token(torch.cat([away, geo, geo - geo_own, other[..., None].float(), off / unit[..., None], torch.log(far.clamp_min(1e-9) / unit)[..., None].clamp(-8, 8),
                                  (torch.log(far.clamp_min(1e-9)) - size).clamp(-8, 8)[..., None] / 4, kind], -1))
        a = (self.query(h).view(n, 1, self.heads, 16) * self.key(t).view(n, far.shape[1], self.heads, 16)).sum(-1) / 4
        a = torch.softmax(torch.cat([a, self.none.expand(n, 1, -1)], 1), 1)[:, :-1]
        return self.out(torch.cat([h, torch.einsum("nkh,nkc->nhc", a, away).flatten(1), torch.einsum("nkh,nkhv->nhv", a, self.value(t).view(n, far.shape[1], self.heads, 32)).flatten(1)], 1), fea)

    def out(self, h, fea):
        o = self.last(h)
        return torch.where(fea[:, None], o[:, :48] * self.error[0], 0.5 * self.step * torch.tanh(o[:, 48:] * 2 * self.error[1] / self.step))


def harmonics(pos, eyes):
    """[n, V, 16]: the spherical harmonics (3DGS's order and signs) of the direction from each eye [n, V, 3] to its row [n, 3]."""
    x, y, z = nn.functional.normalize(pos[:, None] - eyes, dim=-1).unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    c = (0.28209479177387814, 0.4886025119029199, 1.0925484305920792, 0.31539156525252005, 0.5462742152960396, 0.5900435899266435, 2.890611442640554, 0.4570457994644658, 0.3731763325901154,
         1.445305721320277)
    return torch.stack([torch.full_like(x, c[0]), -c[1] * y, c[1] * z, -c[1] * x, c[2] * x * y, -c[2] * y * z, c[3] * (2 * zz - xx - yy), -c[2] * x * z, c[4] * (xx - yy),
                        -c[5] * y * (3 * xx - yy), c[6] * x * y * z, -c[7] * y * (4 * zz - xx - yy), c[8] * z * (2 * zz - 3 * xx - 3 * yy), -c[7] * x * (4 * zz - xx - yy), c[9] * z * (xx - yy),
                        -c[5] * x * (xx - 3 * yy)], -1)


def rows_of(folder: Path, lam: float, most: int = 10 ** 6, sets: str = "012", every: int = 1) -> dict:
    """Every file's rows (or every second, third, ... of them) on the card: the table of all rows that are read (pos, dec, fea) and, a row, its place there (`at`), its neighbours' of the sets asked for (`near`), their distances, what the
    coding took (`want`), what an error of it counts (`seen`; 1 on average over a scene) and which part of that each of the scene's views (`eyes` [scenes, V, 3]) has (`counts`)."""
    files = [torch.load(f, map_location="cpu", weights_only=True, mmap=True) for f in sorted(folder.glob("*.pt"))[: most]]
    kept = [] if sets == "own" else [int(c) for c in sets]
    table, joined = {k: [] for k in ("pos", "dec", "fea")}, {k: [] for k in ("at", "near", "far", "want", "seen", "scene", "counts")}
    V = max(r["counts"].shape[1] for r in files)
    fill = lambda x, dim: nn.functional.pad(x, (0, V - x.shape[1]) if dim == 1 else (0, 0, 0, V - len(x)))                                                     # noqa: E731
    a = 0
    for k, r in enumerate(files):
        here, seen, counts, K = r[lam], r["seen"][:: every], r["counts"][:: every], r["K"]
        n = len(seen)
        columns = torch.cat([torch.arange(j * K, (j + 1) * K) for j in kept]) if kept else torch.zeros(0, dtype=torch.long)
        at, near = here["at"][:: every].long(), here["near"][:: every].long()[:, columns]
        who, places = torch.unique(torch.cat([at, near.flatten()]), return_inverse=True)                 # (only the rows that are read take room)
        for name in table:
            table[name].append(here[name][who])
        joined["at"].append((places[: n] + a).to(D))
        joined["near"].append((places[n:].view(n, -1) + a).int().to(D))
        joined["far"].append(here["far"][:: every][:, columns].to(D))
        joined["want"].append((here["own"][:: every].float() - here["dec"][at].float())[:, :48].half().to(D))
        joined["seen"].append((seen * n / seen.sum()).to(D))
        joined["scene"].append(torch.full((n,), k, device=D))
        joined["counts"].append(fill(counts / seen[:, None].clamp_min(1e-30), 1).half().to(D))
        a += len(who)
    out = {"eyes": torch.stack([fill(r["eyes"], 0) for r in files]).to(D), "given": sets}
    for name in list(joined):
        out[name] = torch.cat(joined.pop(name))
    for name in list(table):                                            # (the large ones go to the card piece by piece: joined there, they would need their room twice)
        pieces, at = table.pop(name), 0
        out[name] = torch.empty((a, *pieces[0].shape[1:]), dtype=pieces[0].dtype, device=D)
        while pieces:
            x = pieces.pop(0)
            out[name][at: at + len(x)] = x.to(D)
            at += len(x)
    return out


def errors(r: dict, i, wrong):
    """[n, V, 3]: the squared errors of the colours that the views see, each times the part of the row's count that the view has. wrong [n, 48]. The rasteriser takes a colour below 0 as 0: what is
    wrong below it is not seen (1 above: the picture as a whole is cut there, not the row's colour)."""
    at = r["at"][i]
    y, own = harmonics(r["pos"][at], r["eyes"][r["scene"][i]]), r["dec"][at, :48].float() + r["want"][i].float()
    true = torch.einsum("nvk,nkc->nvc", y, own.view(-1, 16, 3)) + 0.5
    return ((true + torch.einsum("nvk,nkc->nvc", y, wrong.view(-1, 16, 3))).clamp_min(0) - true.clamp_min(0)).pow(2) * r["counts"][i].float()[..., None]


def asked(net, r: dict, i):
    at = r["at"][i]
    if not net.sets:
        return net(r["dec"][at].float(), r["fea"][at])
    near = r["near"][i].long()
    return net(r["dec"][at].float(), r["fea"][at], r["dec"][near].float(), r["fea"][near], r["pos"][near] - r["pos"][at][:, None], r["far"][i], r["given"])


@torch.no_grad()
def judged(net, r: dict, rows=None) -> dict:
    """{path: [the share (%) of the squared error that is gone: of the colours that the views see, and of the coefficients by degree]}, and by scene (colours)."""
    left, had = torch.zeros(2, 49, device=D, dtype=torch.float64), torch.zeros(2, 49, device=D, dtype=torch.float64)
    scenes = torch.zeros(int(r["scene"].max()) + 1, 2, device=D, dtype=torch.float64)
    for i in (torch.arange(len(r["at"]), device=D) if rows is None else rows).split(4096):
        want, got, f, w = r["want"][i].float(), asked(net, r, i), r["fea"][r["at"][i]], r["seen"][i, None].double()
        e = [torch.cat([x.double().pow(2), errors(r, i, x).sum((1, 2)).double()[:, None]], 1) * w for x in (got - want, -want)]
        for p, rows_ in enumerate((f, ~f)):
            left[p] += e[0][rows_].sum(0)
            had[p] += e[1][rows_].sum(0)
        scenes.index_add_(0, r["scene"][i], torch.stack([e[0][:, 48], e[1][:, 48]], 1))
    out = {p: [round(100 * (1 - left[k][a: b].sum() / had[k][a: b].sum()).item(), 2) for a, b in ((48, 49), *DEGREES)] for k, p in enumerate(("fea", "feq"))}
    return {**out, "both": round(100 * (1 - left[:, 48].sum() / had[:, 48].sum()).item(), 2), "share of fea": round((had[0, 48] / had[:, 48].sum()).item(), 3),
            "scenes": [round(v, 1) for v in (100 * (1 - scenes[:, 0] / scenes[:, 1])).tolist()][: 8]}


def main():
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    plain, batch = float(os.environ.get("PLAIN", 0.01)), int(os.environ.get("BATCH", 2048))              # (plain: how much of the coefficients' own squared error is added)
    folder, out, lam, sets, steps = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), sys.argv[4], int(sys.argv[5])
    width, seed, most = (int(sys.argv[i]) if len(sys.argv) > i else v for i, v in ((6, 256), (7, 0), (8, 10 ** 6)))
    torch.manual_seed(seed)
    t0 = time.time()
    train, dev = rows_of(folder / "train", lam, most, sets), rows_of(folder / "dev", lam, sets=sets)
    n = len(train["at"])
    some = torch.arange(0, n, max(1, n // 200000), device=D)
    x, want, f, w = train["dec"][train["at"][some]].float(), train["want"][some].float(), train["fea"][train["at"][some]], train["seen"][some, None]
    error = torch.stack([((want.pow(2) * w)[r].sum(0) / w[r].sum()).sqrt() for r in (f, ~f)])
    step = 2 * want[~f].abs().max().item()                              # (the values lie within half a step)
    net = Restorer(x.mean(0), x.std(0).clamp_min(1e-4), error, step, sets, width, masked=True).to(D)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    print(f"{n} rows to learn from, {len(dev['at'])} of dev, step {step:.4f}, {sum(p.numel() for p in net.parameters())} numbers, read in {time.time() - t0:.0f} s; "
          f"error (rms, counted) fea {error[0].pow(2).sum().sqrt():.4f}, feq {error[1].pow(2).sum().sqrt():.4f}", flush=True)
    chance = train["seen"].double().sqrt().cumsum(0).float()            # (drawn by the root of what they count, and the other root on their loss)
    size = sum((errors(train, i, -train["want"][i].float()).sum((1, 2)) * train["seen"][i]).sum() for i in some.split(4096)) / w.sqrt().sum()
    curve, t0 = [], time.time()
    for k in range(1, steps + 1):
        i = torch.searchsorted(chance, torch.rand(batch, device=D) * chance[-1]).clamp_max(n - 1)
        wrong = asked(net, train, i) - train["want"][i].float()
        loss = ((errors(train, i, wrong).sum((1, 2)) + plain * wrong.pow(2).sum(1)) * train["seen"][i].sqrt()).mean() / size
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        plan.step()
        if k % max(1, steps // 8) == 0:
            curve.append({"step": k, "seconds": round(time.time() - t0), "dev": judged(net, dev)})
            print(json.dumps(curve[-1]), flush=True)
    rec = {"lambda": lam, "sets": sets, "steps": steps, "width": width, "seed": seed, "rows": n, "curve": curve, "train": judged(net, train, torch.randperm(n, device=D)[: 200000])}
    print("on rows it learnt from:", {k: v for k, v in rec["train"].items() if k != "scenes"}, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    torch.save({"net": net.state_dict(), "step": step, "sets": sets, "width": width, "masked": True}, out.with_suffix(".pt"))


if __name__ == "__main__":
    main()
