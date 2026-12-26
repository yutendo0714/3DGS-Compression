"""E091 hand probe 9 (descriptive; E091's criteria are unchanged): the rows coded through fea's latents as sources for feq's copies. All
of them are decoded before the first feq symbol, whatever their stage, and there are about three times as many as feq rows; E084's
memory of feq holds the earlier stages' feq rows only. The head EPA with one-channel blocks (hand probe 4's "EPA one") without what
E084's head says of the candidates (fcgs_combined_reader.by_distance: that head knows feq rows only), its loop, seed, batches
and rows of dev (those of stages 1-3), for feq only:

  A     E084's 64 candidates: the nearest feq rows of the earlier stages
  AB    the 64 nearest of these and of the 64 nearest fea rows; a fea row shows its decoded colour (between the steps), no error of
        FM's, and its weight gets a learnt factor per range and block
  B     the 64 nearest fea rows only

Usage (PYTHONPATH src): python e091_fea_source_probe.py cap_gb rows_dir colours_dir probe2.json out.json [steps [dev files]]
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
from gsclab.fcgs_memory import NEAR, distance_features

PIECE, FEA = 1024, 3                          # the gap a fea row shows
ARMS = ("A", "AB", "B")


def merged(f: dict, which: str) -> dict:
    """The features over the arm's candidates, nearest first."""
    parts = []
    if "A" in which:
        parts.append({"v": f["v"], "e": f["e"], "lk": f["lk"], "d2": f["a_d2"], "diff": f["a_diff"], "gap": f["gap"]})
    if "B" in which:
        none = torch.zeros_like(f["b_c"])
        parts.append({"v": f["b_c"], "e": none, "lk": none, "d2": f["b_d2"], "diff": f["b_diff"], "gap": torch.full_like(f["gap"], FEA)})
    all_ = {k: torch.cat([p[k] for p in parts], 1) for k in parts[0]}
    i = all_["d2"].topk(NEAR, 1, largest=False, sorted=True).indices
    got = {k: torch.gather(v, 1, i if v.dim() == 2 else i[..., None].expand(-1, -1, v.shape[-1])) for k, v in all_.items()}
    far = distance_features(got["d2"], got["diff"], torch.ones(len(i), dtype=torch.bool, device=i.device))
    stats = f["stats"].clone()
    stats[..., 2] = far["log_d2_1"][:, None] / 10
    out = {k: v for k, v in f.items() if k[:2] not in ("a_", "b_")}
    return {**out, "v": got["v"], "e": got["e"], "lk": got["lk"], "gap": got["gap"], "logd": far["logd"], "offsets": far["offsets"], "stats": stats}


class SourceReader(CombinedReader):
    def __init__(self, which: str):
        super().__init__("feq", "net", True, True, seed=STREAMS.index("feq"), past=True, block=1, alone=True)
        self.which = which
        self.other = nn.Parameter(torch.zeros(len(self.by_block.here), self.R))

    def constants(self) -> list:
        return [*super().constants(), self.other]

    def forward(self, f: dict, x: torch.Tensor | None = None) -> tuple:
        f = self.shown(merged(f, self.which))
        s = self.candidates(f)
        update = self.so_far(self.evidence(f, s, self.mixture(f, s, self.by_group, wide=True), x, slice(None)))
        update["S"] = update["S"] + (f["gap"] == FEA).float()[:, None, None] * self.other[None, :, :, None]
        got = self.mixture(f, s, self.by_block, update=update)
        return got["means"], got["scales"], got["probs"]


def with_sources(rows: Path, colours: Path) -> dict:
    """A row file whose feq rows also hold both sets' distances and the fea rows' colours (the other streams: their number of rows)."""
    item, c = torch.load(rows, weights_only=True, map_location="cpu"), torch.load(colours, weights_only=True, map_location="cpu")["feq"]
    assert torch.equal(item["feq"]["x"], c["x"])
    item["feq"]["f"].update({k: c[k] for k in ("a_d2", "a_diff", "b_d2", "b_diff", "b_c")})
    for s in ("fea", "geo"):
        item[s]["f"] = {"stage": item[s]["f"]["stage"]}
    return item


class Buffer(ET.RowBuffer):
    where: Path

    def _read(self):
        try:
            for f in self.order:
                if not self._put(self.ahead, with_sources(f, Buffer.where / f.name)):
                    return
        except BaseException as e:            # noqa: BLE001 - handed over, raised in the main thread
            self.error = e


@torch.no_grad()
def measured(readers: dict, item: dict) -> dict:
    v, col = item["feq"], Columns("feq", "cuda")
    tot, near = {}, 0.0
    for i in range(0, len(v["x"]), PIECE):
        f, x = unpack({k: t[i: i + PIECE] for k, t in v["f"].items()}, "cuda"), v["x"][i: i + PIECE].cuda().float()
        rows = {name: sum(mixture_bits(x[:, h], *model_mixture(f, j, col, memory)).double().sum(-1) for j, h in enumerate(col.here))
                for name, memory in (("FM", False), ("M", True))}
        rows.update({a: r.bits(f, x).double().sum(-1) for a, r in readers.items()})
        stage = nn.functional.one_hot(f["stage"], 4).double()
        for a, b in rows.items():
            tot[a] = tot.get(a, 0) + b @ stage
        near = near + (merged(f, "AB")["gap"] == FEA).double().mean(1) @ stage
    count = nn.functional.one_hot(v["f"]["stage"].long(), 4).sum(0).tolist()
    return {"feq": {"bits": {a: t.tolist() for a, t in tot.items()}, "fea_share": [s / max(n, 1) for s, n in zip(near.tolist(), count)],
                    "fm0": v["fm0"], "part_rows": v["part_rows"], "drawn": v["drawn"]}}


def main() -> None:
    cap, rows_dir, where, before, out = float(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), json.load(open(sys.argv[4])), sys.argv[5]
    steps, batch = int(sys.argv[6]) if len(sys.argv) > 6 else before["steps"], before["batch"]
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    names = before["train_files"]
    Buffer.where = where / "train"
    torch.manual_seed(0)
    readers = {a: SourceReader(a).cuda() for a in ARMS}
    groups = [([p for r in readers.values() for p in r.constants()], 1e-2), ([p for r in readers.values() for p in r.network()], 1e-3)]
    opt = torch.optim.Adam([{"params": p, "lr": lr} for p, lr in groups], fused=True)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t / steps)))
    buffer = Buffer([rows_dir / "seed0" / "train" / n for n in names], 16, 10, 0)
    buffer.start(steps, batch)
    sums, t0, curve = 0, time.time(), []
    for step in range(1, steps + 1):
        rows = buffer.next()["feq"]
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
            old = next((c["EPA one/feq"] for c in before.get("four", []) if c["step"] == step), None)
            curve.append({"step": step, **mean})
            print(f"step {step}, {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB; bits a row: A {mean['A']:.4f}; less: "
                  + ", ".join(f"{a} {mean['A'] - v:+.4f}" for a, v in mean.items() if a != "A") + (f"; with E084's head {mean['A'] - old:+.4f}" if old else ""), flush=True)
            sums = 0
    buffer.close()
    torch.save({a: r.state_dict() for a, r in readers.items()}, str(Path(out).with_suffix(".pt")))
    res = {"train_files": names, "steps": steps, "batch": batch, "curve": curve, "dev": {}}
    for mark in sorted(rows_dir.glob("seed0/dev/*.done"))[: int(sys.argv[7]) if len(sys.argv) > 7 else None]:
        res["dev"][mark.stem] = [measured(readers, with_sources(mark.parent / n, where / "dev" / n)) for n in json.loads(mark.read_text())["files"]]
        json.dump(res, open(out, "w"))
    print(f"done, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
