"""Does the exact size count (gsclab.fcgs_coded_sizes) give every bit count of the memory line's evaluations? (2026-12-26)

E086's evaluation (E084's M and the posterior, seed 0) of dev's smallest scene (309,030 Gaussians), with every call counted twice:
fcgs_memory_train.code_group as it is now against fcgs_dict.encode_mixed_chunks (which wrote the files until 2026-12-26), and
fcgs_posterior.GroupCounter against GroupWriter (whose bytes the decode check reads back). Any difference stops the run. The
seconds include the wait for each side's own results.
Usage (scripts/analysis/hand_probes/ops/guarded_run.sh): python e091_count_check.py
"""
import json, os, tempfile, time

import torch

import gsclab.fcgs_memory_train as T
import gsclab.fcgs_posterior as PO
from gsclab.fcgs_dict import CODER_CHUNK, STREAMS, encode_mixed_chunks
from gsclab.fcgs_train import scene_id, splits

torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GSCLAB_GPU_FRACTION", 0.125)))
count, counter = T.code_group, PO.GroupCounter
tally = {k: {"calls": 0, "bits": 0, "old_s": 0.0, "new_s": 0.0} for k in ("one file", "blocks")}


def clocked(f, side, kind):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = f()
    torch.cuda.synchronize()
    tally[kind][side] += time.perf_counter() - t
    return out


def files(x, q, sub, mem):
    with tempfile.TemporaryDirectory() as folder:
        means, scales, probs = T.mixture_lists(sub, mem)
        return encode_mixed_chunks(x.contiguous().view(-1), means, scales, probs, q.contiguous().view(-1), folder, "c", CODER_CHUNK)


def both(x, q, sub, mem, stream, g, i, j):
    new = clocked(lambda: count(x, q, sub, mem, stream, g, i, j), "new_s", "one file")
    old = clocked(lambda: files(x, q, sub, mem), "old_s", "one file")
    fm = count(x, q, sub, None, stream, g, i, j)
    assert new == old and fm == files(x, q, sub, None), (stream, g, i, j, new, old)
    tally["one file"]["calls"] += 1
    tally["one file"]["bits"] += old
    return new


class Both:
    def __init__(self, x, q):
        self.new, self.old = counter(x, q), PO.GroupWriter(x, q)

    def block(self, *a):
        clocked(lambda: self.new.block(*a), "new_s", "blocks")
        clocked(lambda: self.old.block(*a), "old_s", "blocks")

    @property
    def bits(self):
        new = clocked(lambda: self.new.bits, "new_s", "blocks")
        assert new == self.old.bits, (new, self.old.bits)
        tally["blocks"]["calls"] += 1
        tally["blocks"]["bits"] += new
        return new


T.code_group, PO.GroupCounter = both, Both
cfg = T.load_config("configs/fcgs/e086.yaml", ["checkpoint=outputs/E084/phase1/lmb0.0004/M_seed0/checkpoint.pt"])
ply = [p for p in splits()["dev"] if scene_id(p).startswith("23a1c81013")]
assert len(ply) == 1
model, extras, heads = T.trained_heads(cfg)
out = PO.evaluate(T, model, extras, heads, ply, cfg, PO.plan_of(cfg), True)
v = out[scene_id(ply[0])]
print(json.dumps({s: v[s] for s in STREAMS}), "peak GiB", v["peak_gib"])
print("every count equal:", json.dumps({k: {a: round(b, 1) for a, b in t.items()} for k, t in tally.items()}))
