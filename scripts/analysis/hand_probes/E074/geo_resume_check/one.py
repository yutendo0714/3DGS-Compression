"""One short training of E074's loop on real scenes with the gsclab of PYTHONPATH: 11 of the smallest training scenes (68 MB
at most; the smallest one stands for the dev scene), 4 parts, 2,048 rows a step. argv: output folder, arm, steps between saves (0: the module has no saves)."""
import json
import sys
from pathlib import Path

import torch

out, arm, every = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
torch.cuda.set_per_process_memory_fraction(0.8 / 23.9)
from gsclab import fcgs_geo_heldout as GH
from gsclab import fcgs_geo_train as G

print("module:", G.__file__, flush=True)
if every:
    G.ExactResume.__init__.__defaults__ = (every,)
whole = G.splits()
sizes = json.loads(Path("/workspace/3DGS-Compression/logs/e074_train_sizes.json").read_text())
small = sorted(range(len(sizes)), key=lambda i: sizes[i][0])[:12]
G.splits = lambda: {"train": [whole["train"][i] for i in sorted(small[1:])], "dev": [whole["train"][small[0]]], "test": []}
out.mkdir(parents=True, exist_ok=True)
sys.exit(GH.main(["/workspace/3DGS-Compression/configs/fcgs/e074.yaml", "v_star=G3e", f"arm={arm}", "lam=0.0004", "seed=1",
                  "steps=400", "batch=2048", "buffer_parts=4", "refresh_every=20", "log_every=10", "dev_every=200",
                  "dev_scenes=1", "threads=2", f"data.model_path={out}"]))
