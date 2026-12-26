"""gsclab.fcgs_head_learning on the card: a reader that learns on a scene's rows gives the same bits with captured graphs as without, and again when the scene is run
again (what an encoder and a decoder rely on). Rows of a dev scene's row file stand for the decoded files.

Usage (PYTHONPATH src): python e092_learning_check.py cap_gb checkpoint arm row_file [row_file ...]"""
import sys
import time

import torch

from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_error_train as ET
from gsclab.fcgs_error_memory import STREAMS, unpack
from gsclab.fcgs_head_learning import LearningReader
from gsclab.fcgs_passes import Answers

cap, checkpoint, arm, files = float(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
torch.cuda.set_per_process_memory_fraction(cap / 23.99)
trained, cfg = CT.load_readers(checkpoint, [arm])
_, extras, _ = CT.frozen(cfg["memory"], int(cfg["seed"]), cfg)
LEARN = {"head 3e-4": {"head": 3e-4}, "head 1e-3, FM 1e-4, ramp": {"head": 1e-3, "fm": 1e-4, "ramp": 64}, "numbers": {"numbers": 1e-3, "ramp": 64}}
FILE = 4096                                                             # (half of a codec's file: two of them per row file and stream)
good = True
for s in STREAMS:
    rows = [ET.loaded(f)[s] for f in files]
    q = extras[s].__dict__.get("_steps", torch.ones(len(rows[0]["x"][0]), device="cuda"))
    for name, learn in LEARN.items():
        runs = {}
        for graphs in (False, True):
            reader = LearningReader(trained[arm][s], learn, FILE, heads_out=extras[s].heads_out if learn.get("fm") else None, graphs=graphs)
            answers, t0 = Answers(graphs), time.time()
            for again in range(2):                                      # the scene, and the scene again
                reader.begin_stream(0, q)
                bits = []
                for v in rows:
                    f, x = unpack(v["f"], "cuda"), v["x"].to("cuda").float()
                    for a in range(0, len(x), ET.PIECE):
                        part, xs = {k: t[a: a + ET.PIECE] for k, t in f.items()}, x[a: a + ET.PIECE]
                        got = answers({"r": reader}, part, xs, q)["r"]
                        bits.append((got[0].double().sum(), got[1].double().sum()))
                        with torch.no_grad():
                            reader.follow(part, xs, a, len(x))
                runs[graphs, again] = torch.tensor([[float(b) for b in p] for p in bits] + [[sum(float(p.double().abs().sum()) for p in reader.state_dict().values())] * 2])
            seconds = time.time() - t0
        with torch.no_grad():                                           # (512 rows at a time: a whole file at once takes 2 GB)
            still = 0.0
            for v in rows:
                f, x = unpack(v["f"], "cuda"), v["x"].to("cuda").float()
                still += sum(float(trained[arm][s].bits({k: t[a: a + 512] for k, t in f.items()}, x[a: a + 512]).double().sum()) for a in range(0, len(x), 512))
        same = [torch.equal(runs[False, 0], runs[k]) for k in ((False, 1), (True, 0), (True, 1))]
        good &= all(same)
        print(f"{s} {name}: again / graphs / graphs again the same {same}; bits against the still head {100 * (runs[True, 0][:-1, 0].sum().item() / still - 1):+.3f} %; "
              f"{seconds:.0f} s with graphs, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
        del reader, answers
        torch.cuda.empty_cache()
print("all the same" if good else "NOT the same", flush=True)
sys.exit(0 if good else 1)
