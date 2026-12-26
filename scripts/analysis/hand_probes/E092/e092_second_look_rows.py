"""E091's hand probe 16, first half: what a trained head's own errors were at every row of a part. The head reads FM's errors at the rows decoded before,
not its own; the decoder knows its own too. For the first part of scenes, in the coding order, all rows (gsclab.fcgs_scene_errors.scene_record
with captured graphs): the CDF of the head's mixtures at the two edges of every live symbol, the bits, the 64 candidates of every row, and which
Gaussians are fea's and which feq's. e092_second_look_fit.py asks what they are worth.

Usage (PYTHONPATH src): python e092_second_look_rows.py cap_gb checkpoint arm out_folder train|dev scenes ("a:b" of the split) [most Gaussians of a scene]
A scene with more Gaussians than that is skipped (whole first parts only: the density of the memory is the real one)."""
import sys
import time
from pathlib import Path

import numpy as np
import torch

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_error_train as ET
from gsclab import fcgs_scene_errors as SE
from gsclab.fcgs_error_memory import STREAMS
from gsclab.fcgs_passes import Answers
from gsclab.fcgs_train import scene_id, splits

cap, checkpoint, arm, out, split, of = float(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5], sys.argv[6]
most = int(sys.argv[7]) if len(sys.argv) > 7 else fb.STEP
torch.cuda.set_per_process_memory_fraction(cap / 23.99)
readers, cfg = CT.load_readers(checkpoint, [arm])
model, extras, heads = CT.frozen(cfg["memory"], int(cfg["seed"]), cfg)
now = {}


class Recording(Answers):
    """The readers' answers, a copy of each kept on the CPU (in the coding order)."""

    def __call__(self, asked: dict, f: dict, x: torch.Tensor, q: torch.Tensor) -> dict:
        got = super().__call__(asked, f, x, q)
        (bits, edges), = got.values()
        now["bits"].append(bits.float().cpu())
        now["edges"].append(edges.cpu())
        return got


def searched(*args, plain=ET.searched, **kw):
    """fcgs_error_train.searched, the candidates of every row kept."""
    for g, rows, found, offsets in plain(*args, **kw):
        assert not found["bank"].any() if "bank" in found else True
        now["i"].append(np.where(found["valid"][:, None], found["i"], -1).astype(np.int32))
        now["stage"].append(np.full(len(rows), g, np.int8))
        yield g, rows, found, offsets


def stream_bits(*args, plain=SE.stream_bits, **kw):
    now.clear()
    now.update(bits=[], edges=[], i=[], stage=[])
    got = plain(*args, **kw)
    kept[args[5]] = {"bits": torch.cat(now["bits"]), "edges": torch.cat(now["edges"], 1), "i": torch.from_numpy(np.concatenate(now["i"])),
                     "stage": torch.from_numpy(np.concatenate(now["stage"]))}
    return got


def cue_makers(s, parts, *args, plain=SE.cue_makers, **kw):
    kept["mask_fea"], kept["mask_feq"] = (parts[-1][k].cpu() for k in ("mask_fea", "mask_feq"))
    return plain(s, parts, *args, **kw)


ET.searched, SE.stream_bits, SE.cue_makers = searched, stream_bits, cue_makers
SE.parts_of = lambda ply, device="cpu", plain=SE.parts_of: (*(t[: fb.STEP] for t in plain(ply, device=device)[:2]), 1)
a, b = (int(v) if v else None for v in of.split(":"))
answers = Recording(True)
(out / split).mkdir(parents=True, exist_ok=True)
for ply in splits()[split][a:b]:
    sid = scene_id(ply)
    target = out / split / f"{sid[:12]}.pt"
    with open(ply, "rb") as f:
        n = int(f.read(4096).split(b"element vertex ")[1].split()[0])
    if target.exists() or n > most:
        print(f"{sid[:12]}: {'there' if target.exists() else f'{n} Gaussians, left out'}", flush=True)
        continue
    kept, t0 = {}, time.time()
    rec = SE.scene_record(model, extras, heads, readers, ply, [], cfg["memory"], CT.file_rows_of(cfg), 0, (), answers)
    for s in STREAMS:
        off = kept[s]["bits"].double().sum().item() / rec[s]["ideal"][arm] - 1        # (the channels that never move are not among the kept)
        assert abs(off) < 2e-3, (s, off)
        assert len(kept[s]["i"]) == len(kept[s]["bits"]) == rec[s]["rows"]
    torch.save({**kept, "record": {s: rec[s] for s in STREAMS}, "arm": arm, "checkpoint": checkpoint}, target.with_suffix(".tmp"))
    target.with_suffix(".tmp").rename(target)
    total = {k: sum(rec[s]["ideal"][k] for s in STREAMS) for k in ("FM", arm)}
    print(f"{sid[:12]}: {rec['gaussians']} Gaussians, {time.time() - t0:.0f} s, peak {rec['peak_gib']} GiB, {100 * (1 - total[arm] / total['FM']):.2f} % fewer bits than FM",
          flush=True)
