"""Where the bits are left: per stream and live channel the bits a row under FM and under a trained head, on dev's drawn rows (the CPU).
    e092_channel_bits.py <checkpoint> <arm> <folder of dev row files> <files> <out.json>"""
import json
import sys
from pathlib import Path

import torch

from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_error_train as ET
from gsclab.fcgs_error_memory import LIVE, STREAMS, Columns, mixture_bits, model_mixture, unpack

torch.set_num_threads(3)
torch.nn.Module.cuda = lambda self, *a, **k: self
readers, cfg = CT.load_readers(sys.argv[1], [sys.argv[2]], device="cpu")
reader = readers[sys.argv[2]]
files = sorted(Path(sys.argv[3]).glob("*_0.pt"))[: int(sys.argv[4])]
out = {}
with torch.no_grad():
    for s in STREAMS:
        col, tot = Columns(s, "cpu"), torch.zeros(2, len(LIVE[s]), dtype=torch.float64)
        rows = 0
        for path in files:
            v = torch.load(path, weights_only=True, map_location="cpu", mmap=True)[s]
            n = v["x"].shape[0]
            pick = torch.arange(0, n, 4)                                   # a quarter of the rows
            for i in range(0, len(pick), 512):
                f = unpack({k: t[pick[i: i + 512]] for k, t in v["f"].items()}, "cpu")
                x = v["x"][pick[i: i + 512]].float()
                for j, here in enumerate(col.here):
                    tot[0, here] += mixture_bits(x[:, here], *model_mixture(f, j, col, False)).double().sum(0)
                tot[1] += reader[s].bits(f, x).double().sum(0)
            rows += len(pick)
        fm, now = (tot / rows).tolist()
        out[s] = {"live": list(LIVE[s]), "rows": rows, "fm": fm, "head": now}
        print(s, rows, "rows; FM", round(sum(fm), 2), "head", round(sum(now), 2), flush=True)
        for c, a, b in zip(LIVE[s], fm, now):
            print(f"   channel {c}: FM {a:.3f}, head {b:.3f} bits, {100 * (a - b) / a:.1f} % fewer", flush=True)
Path(sys.argv[5]).write_text(json.dumps(out))
