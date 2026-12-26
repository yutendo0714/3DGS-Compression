"""E091's hand probe 16, second half: is there anything left in a trained head's own errors (e092_second_look_rows.py)?

F is the CDF of the head's mixture of a symbol, z_lo and z_hi the normal scores of its two edges. A second look codes the symbol under
Phi((z - a) / s): any a and s made of what is decoded before give a valid code, and a = 0, s = 1 is the head's own. The two numbers a symbol tells about
its a and log s are the gradients of its log-likelihood there,

    t1 = E[z | the symbol] = (phi(z_lo) - phi(z_hi)) / p,      t2 = E[z^2 | the symbol] - 1 = (z_lo phi(z_lo) - z_hi phi(z_hi)) / p,

both 0 on average if the head is right about its own errors (p the symbol's probability). Their averages over the rows decoded before say where it is not:

    scene   over all rows of the stream in the files before, per channel (what learning while decoding could find for one shift and one width per channel);
    near    over the row's 16 and 64 nearest rows decoded before, per channel;
    row     the row's own channels decoded before (their t1 and t2, one weight each);
    colour  (geo) the mean t2 of the Gaussian's own fea or feq row.

`linear`: a and log s are linear in them (weights per channel); `net`: a small network of all of them (with the channel's embedding), a and log s its outputs.
Fitted on the train folder's scenes, measured on the dev folder's: points of FM's bits on the scene's first part less than the head alone.

Usage (PYTHONPATH src): python e092_second_look_fit.py cap_gb folder out.json [steps]"""
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn

cap, folder, out, steps = float(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 1500
torch.cuda.set_per_process_memory_fraction(cap / 23.99)
STREAMS, FILE, NEARS, DEV = ("fea", "feq", "geo"), 8192, (16, 64), "cuda"
SET = {"scene": ("scene",), "near": ("near",), "row": ("row",), "colour": ("colour",), "scene+near": ("scene", "near"),
       "all": ("scene", "near", "row", "colour")}


def phi(z):
    return torch.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)


def scores(edges: torch.Tensor) -> tuple:
    """(z_lo, z_hi, ok, t1, t2) of [2, n, C] CDF values; ok False where the edges are too close for them (left to the head)."""
    u = edges.double().clamp(1e-7, 1 - 1e-7)
    lo, hi = torch.special.ndtri(u[0]), torch.special.ndtri(u[1])
    p = u[1] - u[0]
    ok = p > 1e-6
    d = p.clamp_min(1e-6)
    t1 = torch.where(ok, (phi(lo) - phi(hi)) / d, 0.5 * (lo + hi))
    t2 = torch.where(ok, (lo * phi(lo) - hi * phi(hi)) / d, (0.5 * (lo + hi)) ** 2 - 1)
    return lo.float(), hi.float(), ok, t1.clamp(-4, 4).float(), t2.clamp(-1, 9).float()


def averages(t: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
    """[n, ranges, C] means of t [n, C] over each row's nearest rows (zeros for a row without any)."""
    parts = []
    for a in range(0, len(i), 65536):
        at = i[a: a + 65536].to(DEV).long()
        have = (at >= 0).float()[..., None]
        v = t[at.clamp_min(0)] * have
        parts.append(torch.stack([v[:, :k].mean(1) for k in NEARS], 1))
    return torch.cat(parts)


def before(t: torch.Tensor, stage: torch.Tensor) -> torch.Tensor:
    """[n, C + 1]: the mean of t over the rows of the files before the row's own (the coding order), and log(1 + files)."""
    n = len(t)
    starts, files, first = torch.zeros(n, dtype=torch.long, device=DEV), torch.zeros(n, device=DEV), 0
    count = 0
    for g in range(4):
        m = int((stage == g).sum())
        for a in range(0, m, FILE):
            starts[first + a: first + min(a + FILE, m)] = first + a
            files[first + a: first + min(a + FILE, m)] = count
            count += 1
        first += m
    total = torch.cat([torch.zeros(1, t.shape[1], device=DEV, dtype=torch.float64), t.double().cumsum(0)])
    mean = (total[starts] / starts.clamp_min(1)[:, None]).float()
    return mean * (starts[:, None] / (starts[:, None] + 4096.0)), torch.log1p(files)


def scene_of(path: Path) -> dict:
    d, got = torch.load(path, map_location="cpu", weights_only=True), {}
    colour = None
    for s in STREAMS:
        lo, hi, ok, t1, t2 = scores(d[s]["edges"].to(DEV))
        if s != "geo":
            mask = d["mask_" + s].to(DEV)
            colour = torch.zeros(len(mask), 3, device=DEV) if colour is None else colour
            colour[mask.nonzero()[:, 0], STREAMS.index(s)] = t2.mean(1)
            colour[mask.nonzero()[:, 0], 2] = float(s == "fea")
        i = d[s]["i"]
        f = {"scene": torch.stack([before(t1, d[s]["stage"])[0], before(t2, d[s]["stage"])[0]], -1),                       # [n, C, 2]
             "near": torch.cat([averages(t1, i), averages(t2, i)], 1).transpose(1, 2),                                     # [n, C, 4]
             "files": before(t1, d[s]["stage"])[1]}
        if s == "geo":
            f["colour"] = colour
        got[s] = {"lo": lo, "hi": hi, "ok": ok, "t1": t1, "t2": t2, **f}
        got[s] = {k: v.cpu() if k in ("lo", "hi", "ok") else v.cpu().half() for k, v in got[s].items()}
    got["fm"] = sum(d["record"][s]["ideal"]["FM"] for s in STREAMS)
    return got


class Look(nn.Module):
    """a and log s [n, C] of the rows of one stream."""

    def __init__(self, stream: str, C: int, of: tuple, net: bool):
        super().__init__()
        self.of, self.C, self.stream = [k for k in of if k != "colour" or stream == "geo"], C, stream
        wide = {"scene": 2, "near": 4, "colour": 3}
        self.lin = nn.ParameterDict({k: nn.Parameter(torch.zeros(C, wide[k], 2)) for k in self.of if k in wide})
        self.zero = nn.Parameter(torch.zeros(C, 2))
        if "row" in self.of:
            self.row = nn.Parameter(torch.zeros(C, 2 * C, 2))
            self.register_buffer("earlier", torch.tril(torch.ones(C, C), -1))
        if net:
            self.emb = nn.Parameter(torch.randn(C, 16) * 0.5)
            more = sum(wide[k] for k in self.of if k in wide) + 1 + (32 if "row" in self.of else 0)
            self.read = nn.Linear(2 * C, 32, bias=False)
            self.net = nn.Sequential(nn.Linear(more + 16, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 2))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        self.wide = net

    def forward(self, b: dict) -> torch.Tensor:
        n, out, x = len(b["lo"]), self.zero[None], []
        for k in self.of:
            if k == "row":
                own = torch.cat([b["t1"][:, None] * self.earlier, b["t2"][:, None] * self.earlier], -1)                       # [n, C, 2 C]
                out = out + torch.einsum("ncf,cfo->nco", own, self.row)
                x.append(self.read(own) if self.wide else None)
                continue
            v = b[k] if k != "colour" else b[k][:, None].expand(n, self.C, 3)
            out = out + torch.einsum("ncf,cfo->nco", v, self.lin[k])
            x.append(v)
        if self.wide:
            files = b["files"][:, None, None].expand(n, self.C, 1) / 4
            out = out + self.net(torch.cat([*x, files, self.emb[None].expand(n, -1, -1)], -1))
        return out


def between(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """log2 of the normal probability between two scores (the difference of two tails, from the nearer side)."""
    flip = (lo + hi) > 0
    lo, hi = torch.where(flip, -hi, lo), torch.where(flip, -lo, hi)
    return torch.log2((0.5 * (torch.erfc(-hi / math.sqrt(2)) - torch.erfc(-lo / math.sqrt(2)))).clamp_min(1e-9))


def saved(b: dict, o: torch.Tensor) -> torch.Tensor:
    """[n, C] bits less than the head's own under the second look o (a, log s)."""
    a, inv = o[..., 0], torch.exp(-o[..., 1].clamp(-2, 2))
    return torch.where(b["ok"] > 0, between((b["lo"] - a) * inv, (b["hi"] - a) * inv) - between(b["lo"], b["hi"]), 0.0)


def batch(scenes: list, s: str, rows: int, g: torch.Generator) -> dict:
    parts = []
    for d in scenes:
        at = torch.randint(0, len(d[s]["lo"]), (rows // len(scenes),), generator=g)
        parts.append({k: v[at] for k, v in d[s].items()})
    return {k: torch.cat([p[k] for p in parts]).to(DEV).float() for k in parts[0]}


t0 = time.time()
data = {split: {p.stem: scene_of(p) for p in sorted((folder / split).glob("*.pt"))} for split in ("train", "dev")}
print({k: len(v) for k, v in data.items()}, f"scenes read, {time.time() - t0:.0f} s", flush=True)
res = {"steps": steps, "calibration": {}, "gains": {}}
for sid, d in data["dev"].items():                                      # how far the head is from its own errors: means of t1, t2 (0 if it is right)
    res["calibration"][sid] = {s: {"t1": d[s]["t1"].float().mean(0).tolist(), "t2": d[s]["t2"].float().mean(0).tolist()} for s in STREAMS}
for name, net in [(k, False) for k in SET] + [("near", True), ("all", True)]:
    label, gains = f"{name}{' net' if net else ''}", {sid: {} for sid in data["dev"]}
    for s in STREAMS:
        C, g = data["dev"][next(iter(data["dev"]))][s]["lo"].shape[1], torch.Generator().manual_seed(0)
        torch.manual_seed(0)
        look = Look(s, C, SET[name], net).to(DEV)
        opt = torch.optim.Adam([{"params": [p for n, p in look.named_parameters() if n.split(".")[0] in ("lin", "zero", "row")], "lr": 3e-3},
                                {"params": [p for n, p in look.named_parameters() if n.split(".")[0] not in ("lin", "zero", "row")], "lr": 1e-3}])
        for k in range(steps):
            for group, lr in zip(opt.param_groups, (3e-3, 1e-3)):
                group["lr"] = lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * k / steps)))
            b = batch(list(data["train"].values()), s, 8192, g)
            loss = -saved(b, look(b)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            for sid, d in data["dev"].items():
                total, n = 0.0, len(d[s]["lo"])
                for a in range(0, n, 16384):
                    b = {k: v[a: a + 16384].to(DEV).float() for k, v in d[s].items()}
                    total += saved(b, look(b)).double().sum().item()
                gains[sid][s] = 100 * total / d["fm"]
    res["gains"][label] = gains
    v = [sum(x.values()) for x in gains.values()]
    mean = sum(v) / len(v)
    se = (sum((x - mean) ** 2 for x in v) / max(len(v) - 1, 1) / len(v)) ** 0.5
    print(f"{label:12s} {mean:+.3f} +- {se:.3f} points of FM's bits; " + ", ".join(f"{s} {sum(x[s] for x in gains.values()) / len(gains):+.3f}" for s in STREAMS)
          + f"; {time.time() - t0:.0f} s", flush=True)
    out.write_text(json.dumps(res))
