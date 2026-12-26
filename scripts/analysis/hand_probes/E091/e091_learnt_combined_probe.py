"""E091 hand probe 2 (descriptive; E091's criteria are unchanged): does a learnt head keep both gains, the kept errors and the
inferred source, and which parts of gsclab.fcgs_combined_reader does it need? Form net, seed 0's row files (E091's stage 0).

  E           E091's reader (one pass)
  EP          the two-pass reader: temperatures learnt per range, block and channel; the row's own numbers; the gradient goes
              through the first pass
  EP fixed    the temperatures stay at 0.5 and the row's own numbers are not read
  EP detach   EP, but the first pass gives the evidence without a gradient

The arms see the same batches (the training scenes whose row files exist at the start, all of dev's parts for the measurement).

Usage (PYTHONPATH src): python e091_learnt_combined_probe.py cap_gb rows_dir out.json steps [batch [piece [dev files]]]
"""
import json
import math
import sys
import time
from pathlib import Path

import torch

from gsclab import fcgs_error_train as ET
from gsclab.fcgs_combined_reader import OWN, CombinedReader
from gsclab.fcgs_error_memory import STREAMS, Columns, mixture_bits, model_mixture, unpack


class Fixed(CombinedReader):
    """The temperatures at 0.5, no own numbers: what would read them keeps weight 0."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.temper.requires_grad_(False)
        self.lin_own.requires_grad_(False)
        self.net[0].weight.register_hook(lambda g: torch.cat([g[:, :-OWN], torch.zeros_like(g[:, -OWN:])], 1))


class Detach(CombinedReader):
    def forward(self, f, x=None):
        s = self.candidates(f)
        with torch.no_grad():
            ev = self.evidence(f, s, self.mixture(f, s, self.by_group, wide=True), x, slice(None))
        got = self.mixture(f, s, self.by_block, update=self.so_far(ev))
        return got["means"], got["scales"], got["probs"]


ARMS = {"E": (CombinedReader, False), "EP": (CombinedReader, True), "EP fixed": (Fixed, True), "EP detach": (Detach, True)}


def main():
    cap, rows_dir, out, steps = float(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    batch, piece = (int(sys.argv[i]) if len(sys.argv) > i else v for i, v in ((5, 2048), (6, 1024)))
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    torch.manual_seed(0)
    readers = {a: {s: cls(s, "net", True, post, seed=STREAMS.index(s)).cuda() for s in STREAMS} for a, (cls, post) in ARMS.items()}
    every = [r for per in readers.values() for r in per.values()]
    groups = [([p for r in every for p in r.constants() if p.requires_grad], 1e-2), ([p for r in every for p in r.network() if p.requires_grad], 1e-3)]
    opt = torch.optim.Adam([{"params": p, "lr": lr} for p, lr in groups], fused=True)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t / steps)))
    files = sorted(rows_dir.glob("seed0/train/*.pt"))
    buffer = ET.RowBuffer(files, 16, 10, 0)
    buffer.start(steps, batch)
    order, sums, t0, curve = [(a, s) for s in STREAMS for a in ARMS], 0, time.time(), []
    for step in range(1, steps + 1):
        rows = buffer.next()
        opt.zero_grad(set_to_none=True)
        losses = []
        for s in STREAMS:
            xs = rows[s].pop("x")
            n = len(xs)
            got = {a: 0 for a in ARMS}
            for i in range(0, n, piece):
                x = xs[i: i + piece].cuda(non_blocking=True).float()
                f = unpack({k: v[i: i + piece] for k, v in rows[s].items()}, "cuda")
                for a in ARMS:
                    loss = readers[a][s].bits(f, x).sum() / n
                    loss.backward()
                    got[a] = got[a] + loss.detach()
            for a in ARMS:
                torch.nn.utils.clip_grad_norm_(readers[a][s].parameters(), 1.0)
                losses.append(got[a])
        opt.step()
        schedule.step()
        sums = sums + torch.stack(losses).double()
        if step % 100 == 0 or step == steps:
            k = step % 100 or 100
            mean = dict(zip(order, (sums / k).tolist()))
            curve.append({"step": step, **{f"{a}/{s}": mean[a, s] for a, s in order}})
            print(f"step {step}, {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB; bits a row less than E: "
                  + "; ".join(f"{a} " + " ".join(f"{mean['E', s] - mean[a, s]:+.4f}" for s in STREAMS) for a in list(ARMS)[1:]), flush=True)
            sums = 0
    buffer.close()
    torch.save({a: {s: r.state_dict() for s, r in per.items()} for a, per in readers.items()}, str(Path(out).with_suffix(".pt")))
    res = {"train_files": [f.name for f in files], "steps": steps, "batch": batch, "curve": curve, "dev": {}}
    marks = sorted(rows_dir.glob("seed0/dev/*.done"))
    for mark in marks[: int(sys.argv[7]) if len(sys.argv) > 7 else None]:
        res["dev"][mark.stem] = [bits_of(readers, torch.load(mark.parent / n, weights_only=True, map_location="cpu"), piece)
                                 for n in json.loads(mark.read_text())["files"]]
        json.dump(res, open(out, "w"))
    print(f"done, {time.time() - t0:.0f} s", flush=True)


@torch.no_grad()
def bits_of(readers, item, piece):
    """gsclab.fcgs_error_train.file_bits for these arms: {stream: bits by stage under FM, M and every arm, and the scales}."""
    out = {}
    for s in STREAMS:
        v, col, tot = item[s], Columns(s, "cuda"), {}
        for i in range(0, v["x"].shape[0], piece):
            f = unpack({k: t[i: i + piece] for k, t in v["f"].items()}, "cuda")
            x = v["x"][i: i + piece].cuda().float()
            rows = {n: sum(mixture_bits(x[:, h], *model_mixture(f, j, col, m)).double().sum(-1) for j, h in enumerate(col.here))
                    for n, m in (("FM", False), ("M", True))}
            rows.update({a: per[s].bits(f, x).double().sum(-1) for a, per in readers.items()})
            stage = torch.nn.functional.one_hot(f["stage"], 4).double()
            for n, b in rows.items():
                tot[n] = tot.get(n, 0) + b @ stage
        out[s] = {"bits": {k: t.tolist() for k, t in tot.items()}, "fm0": v["fm0"], "part_rows": v["part_rows"], "drawn": v["drawn"]}
    return out


if __name__ == "__main__":
    main()
