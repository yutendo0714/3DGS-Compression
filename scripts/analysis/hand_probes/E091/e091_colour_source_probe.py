"""E091 hand probe 8 (descriptive; E091's criteria are unchanged): what the colours decoded before are worth to the geometry stream.
The head EPA with one-channel blocks (hand probe 4's "EPA one"), its loop, seed, batches and rows of dev, for geo only:

  one    EPA one again (its bits must come out as probe 4's)
  src    the candidates' likeness to the row in decoded colour joins what the row's own symbols say of the source of a copy, from the
         first block on: per candidate the mean of min(((c - c_k) / s)^2, 36) over the coefficients of each degree of the harmonics
         and its logarithm (8 numbers), added to the logarithms of the ranges' weights with learnt weights per range and block (0 at the start)
  own    the row's own 48 colours as inputs of the network (32 learnt numbers of them), nothing about the candidates
  both   src and own

s: per coefficient, the median distance of a row and its 16 nearest candidates in the training rows, as a standard deviation.

Usage (PYTHONPATH src): python e091_colour_source_probe.py cap_gb rows_dir colours_dir probe2.json out.json [steps [dev files]]
"""
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn

from gsclab import fcgs_error_train as ET
from gsclab.fcgs_combined_reader import CombinedReader
from gsclab.fcgs_error_memory import STREAMS, Columns, mixture_bits, model_mixture, unpack

PIECE, READ = 1024, 32
# FCGS's columns: 16 coefficients x 3 colours (gsclab.fcgs_bridge), so 3, 9, 15 and 21 numbers of degrees 0 to 3
DEGREE = torch.tensor([0] * 3 + [1] * 9 + [2] * 15 + [3] * 21)
ARMS = {"one": (False, False), "src": (True, False), "own": (False, True), "both": (True, True)}


class ColourReader(CombinedReader):
    def __init__(self, src: bool, mine: bool, scale: torch.Tensor):
        super().__init__("geo", "net", True, True, seed=STREAMS.index("geo"), past=True, block=1)
        self.src, self.mine = src, mine
        self.register_buffer("scale", scale.clone())
        self.register_buffer("of_degree", nn.functional.one_hot(DEGREE, 4).float() / nn.functional.one_hot(DEGREE, 4).sum(0))        # means [48, 4]
        if src:
            self.colour = nn.Parameter(torch.zeros(self.R * len(self.by_block.here), 8))
        if mine:
            self.read_colour = nn.Linear(48, READ, bias=False)
            old, at = self.net[0], self.net[0].in_features - 4 - 32     # (the row's own numbers and the past stay the last inputs)
            new = nn.Linear(old.in_features + READ, old.out_features)
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, :at], new.weight[:, at + READ:] = old.weight[:, :at], old.weight[:, at:]
                new.bias.copy_(old.bias)
            self.net[0] = new

    def constants(self) -> list:
        return [*super().constants(), *([self.colour] if self.src else [])]

    def forward(self, f: dict, x: torch.Tensor | None = None) -> tuple:
        n = len(x)
        if self.mine:
            seen = self.read_colour((f["own"] / self.scale).clamp(-3, 3))
            f = {**f, "stats": torch.cat([f["stats"], seen[:, None]], -1)}
        s = self.candidates(f)
        update = self.so_far(self.evidence(f, s, self.mixture(f, s, self.by_group, wide=True), x, slice(None)))
        if self.src:
            d = (((f["own"][:, None] - f["cand"]) / self.scale) ** 2).clamp(max=36) @ self.of_degree                                # [n, 64, 4]
            says = torch.cat([-0.5 * d, -torch.log(d + 0.05)], -1) @ self.colour.T                                                  # [n, 64, R U]
            update["S"] = update["S"] + says.view(n, 64, self.R, -1).permute(0, 3, 2, 1)
        got = self.mixture(f, s, self.by_block, update=update)
        return got["means"], got["scales"], got["probs"]


def with_colours(rows: Path, colours: Path) -> dict:
    """A row file whose geo rows also hold the colours (the other streams: what the batches' draws need, their number of rows)."""
    item, c = torch.load(rows, weights_only=True, map_location="cpu"), torch.load(colours, weights_only=True, map_location="cpu")
    assert torch.equal(item["geo"]["x"], c["x"])
    item["geo"]["f"].update(own=c["own"], cand=c["cand"])
    for s in ("fea", "feq"):
        item[s]["f"] = {"stage": item[s]["f"]["stage"]}
    return item


class Buffer(ET.RowBuffer):
    where: Path

    def _read(self):
        try:
            for f in self.order:
                if not self._put(self.ahead, with_colours(f, Buffer.where / f.name)):
                    return
        except BaseException as e:            # noqa: BLE001 - handed over, raised in the main thread
            self.error = e


@torch.no_grad()
def measured(readers: dict, item: dict) -> dict:
    v, col = item["geo"], Columns("geo", "cuda")
    tot = {}
    for i in range(0, len(v["x"]), PIECE):
        f, x = unpack({k: t[i: i + PIECE] for k, t in v["f"].items()}, "cuda"), v["x"][i: i + PIECE].cuda().float()
        rows = {name: mixture_bits(x, *model_mixture(f, 0, col, memory)).double() for name, memory in (("FM", False), ("M", True))}
        rows.update({a: r.bits(f, x).double() for a, r in readers.items()})
        stage = nn.functional.one_hot(f["stage"], 4).double()
        for a, b in rows.items():
            t = tot.setdefault(a, [0, 0])
            t[0], t[1] = t[0] + b.sum(-1) @ stage, t[1] + b.sum(0)
    return {"geo": {"bits": {a: t[0].tolist() for a, t in tot.items()}, "channels": {a: t[1].tolist() for a, t in tot.items()},
                    "fm0": v["fm0"], "part_rows": v["part_rows"], "drawn": v["drawn"]}}


def main() -> None:
    cap, rows_dir, where, before, out = float(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), json.load(open(sys.argv[4])), sys.argv[5]
    steps, batch = int(sys.argv[6]) if len(sys.argv) > 6 else before["steps"], before["batch"]
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    names = before["train_files"]
    Buffer.where = where / "train"
    gaps = [(c["own"][::7, None].float() - c["cand"][::7, :16].float()).abs().flatten(0, 1).median(0).values
            for c in (torch.load(where / "train" / n, weights_only=True, map_location="cpu") for n in names[:16])]
    scale = (torch.stack(gaps).median(0).values / 0.6745).clamp_min(0.5)
    torch.manual_seed(0)
    readers = {a: ColourReader(*v, scale).cuda() for a, v in ARMS.items()}
    groups = [([p for r in readers.values() for p in r.constants()], 1e-2), ([p for r in readers.values() for p in r.network()], 1e-3)]
    opt = torch.optim.Adam([{"params": p, "lr": lr} for p, lr in groups], fused=True)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t / steps)))
    buffer = Buffer([rows_dir / "seed0" / "train" / n for n in names], 16, 10, 0)
    buffer.start(steps, batch)
    sums, t0, curve = 0, time.time(), []
    for step in range(1, steps + 1):
        rows = buffer.next()["geo"]
        opt.zero_grad(set_to_none=True)
        xs = rows.pop("x")
        n, got = len(xs), dict.fromkeys(ARMS, 0)
        for i in range(0, n, PIECE):
            x = xs[i: i + PIECE].cuda(non_blocking=True).float()
            f = unpack({k: v[i: i + PIECE] for k, v in rows.items()}, "cuda")
            for a, r in readers.items():
                loss = r.bits(f, x).sum() / n
                loss.backward()
                got[a] = got[a] + loss.detach()
        for r in readers.values():
            nn.utils.clip_grad_norm_(r.parameters(), 1.0)
        opt.step()
        schedule.step()
        sums = sums + torch.stack(list(got.values())).double()
        if step % 100 == 0 or step == steps:
            mean = dict(zip(ARMS, (sums / (step % 100 or 100)).tolist()))
            curve.append({"step": step, **mean})
            print(f"step {step}, {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB; bits a row: one {mean['one']:.4f}; less: "
                  + ", ".join(f"{a} {mean['one'] - v:+.4f}" for a, v in mean.items() if a != "one"), flush=True)
            sums = 0
    buffer.close()
    torch.save({"readers": {a: r.state_dict() for a, r in readers.items()}, "scale": scale}, str(Path(out).with_suffix(".pt")))
    res = {"train_files": names, "steps": steps, "batch": batch, "scale": scale.tolist(), "curve": curve, "dev": {}}
    for mark in sorted(rows_dir.glob("seed0/dev/*.done"))[: int(sys.argv[7]) if len(sys.argv) > 7 else None]:
        res["dev"][mark.stem] = [measured(readers, with_colours(mark.parent / n, where / "dev" / n)) for n in json.loads(mark.read_text())["files"]]
        json.dump(res, open(out, "w"))
    print(f"done, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
