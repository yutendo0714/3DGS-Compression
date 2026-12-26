"""E091 hand probe 3 (descriptive; E091's criteria are unchanged): probe 2's two-pass head saved about 4 points more than E, four
times what its constants promised. How much of that is the inferred source, and how much would any use of the row's symbols decoded
before give? The arms see the batches of probe 2 (its list of row files, its seed) and are measured on the same rows of dev:

  EO     EP whose temperatures stay at 0: only the four numbers of the row so far (OWN), no update of the candidates' weights
  EA     E with FM's errors on the row's decoded channels as a plain context (fcgs_combined_reader's `past`), one pass
  EPA    both: the inferred source and the plain context
  F      the same head without a memory (every candidate shows FM's own mean and no error, the memory's share starts at 3e-7)
  FA     F with the plain context: the strongest head that reads no other row

Usage (PYTHONPATH src): python e091_row_context_probe.py cap_gb rows_dir probe2.json out.json [steps [dev files]]
"""
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e091_learnt_combined_probe import bits_of  # noqa: E402
from gsclab import fcgs_error_train as ET  # noqa: E402
from gsclab.fcgs_combined_reader import CombinedReader  # noqa: E402
from gsclab.fcgs_error_memory import STREAMS, TOP, moments, unpack  # noqa: E402

PIECE = 1024


class OwnNumbers(CombinedReader):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        with torch.no_grad():
            self.temper.zero_()
        self.temper.requires_grad_(False)


def hidden(f: dict) -> dict:
    """The features of a row without its memory: every candidate at FM's mean here, without an error, at the same distance."""
    mu, lp = moments(f["m"], f["ls"], f["lw"])
    at = torch.arange(TOP, device=mu.device)
    stats = f["stats"].clone()
    stats[..., :3] = 0                                                 # the weights' entropy and maximum, the nearest one's distance
    return {**f, "v": mu[:, None].expand_as(f["v"]), "e": torch.zeros_like(f["e"]), "lk": lp[:, None].expand_as(f["lk"]),
            "logw": torch.full_like(f["logw"], -math.log(TOP)), "top": at.expand_as(f["top"]), "lw_all": torch.full_like(f["lw_all"], -math.log(64)),
            "logd": torch.zeros_like(f["logd"]), "offsets": torch.zeros_like(f["offsets"]), "gap": torch.zeros_like(f["gap"]), "stats": stats,
            "A": torch.full_like(f["A"], -15.0)}


class Blind(CombinedReader):
    def forward(self, f, x=None):
        return super().forward(hidden(f), x)


ARMS = {"EO": (OwnNumbers, True, False), "EA": (CombinedReader, False, True), "EPA": (CombinedReader, True, True), "F": (Blind, False, False),
        "FA": (Blind, False, True)}                                    # class, post, past


def main():
    cap, rows_dir, before, out = float(sys.argv[1]), Path(sys.argv[2]), json.load(open(sys.argv[3])), sys.argv[4]
    steps, batch = int(sys.argv[5]) if len(sys.argv) > 5 else before["steps"], before["batch"]
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    torch.manual_seed(0)
    readers = {a: {s: cls(s, "net", True, post, seed=STREAMS.index(s), past=past).cuda() for s in STREAMS} for a, (cls, post, past) in ARMS.items()}
    every = [r for per in readers.values() for r in per.values()]
    groups = [([p for r in every for p in r.constants() if p.requires_grad], 1e-2), ([p for r in every for p in r.network() if p.requires_grad], 1e-3)]
    opt = torch.optim.Adam([{"params": p, "lr": lr} for p, lr in groups], fused=True)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t / steps)))
    files = [rows_dir / "seed0" / "train" / n for n in before["train_files"]]
    buffer = ET.RowBuffer(files, 16, 10, 0)
    buffer.start(steps, batch)
    order, sums, t0, curve = [(a, s) for s in STREAMS for a in ARMS], 0, time.time(), []
    for step in range(1, steps + 1):
        rows = buffer.next()
        opt.zero_grad(set_to_none=True)
        losses = []
        for s in STREAMS:
            xs = rows[s].pop("x")
            n, got = len(xs), {a: 0 for a in ARMS}
            for i in range(0, n, PIECE):
                x = xs[i: i + PIECE].cuda(non_blocking=True).float()
                f = unpack({k: v[i: i + PIECE] for k, v in rows[s].items()}, "cuda")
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
            old = next((c for c in before["curve"] if c["step"] == step), None) if steps == before["steps"] else None
            print(f"step {step}, {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB; bits a row"
                  + (" less than probe 2's E: " if old else ": ")
                  + "; ".join(f"{a} " + " ".join(f"{(old[f'E/{s}'] - mean[a, s]) if old else mean[a, s]:+.4f}" for s in STREAMS) for a in ARMS), flush=True)
            sums = 0
    buffer.close()
    torch.save({a: {s: r.state_dict() for s, r in per.items()} for a, per in readers.items()}, str(Path(out).with_suffix(".pt")))
    res = {"train_files": before["train_files"], "steps": steps, "batch": batch, "curve": curve, "dev": {}}
    marks = sorted(rows_dir.glob("seed0/dev/*.done"))
    for mark in marks[: int(sys.argv[6]) if len(sys.argv) > 6 else None]:
        res["dev"][mark.stem] = [bits_of(readers, torch.load(mark.parent / n, weights_only=True, map_location="cpu"), PIECE)
                                 for n in json.loads(mark.read_text())["files"]]
        json.dump(res, open(out, "w"))
    print(f"done, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
