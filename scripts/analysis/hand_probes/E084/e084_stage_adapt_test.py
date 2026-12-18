"""CPU checks of probe 9's stage copies (e084_stage_adapt_probe.py), on a freshly initialised geo extra:
  1. the variants' names, targets and copy counts (FMa1/2/4, Ma1/2/4: 1, 2, 4 copies) and the stage -> copy maps;
  2. every copy starts as FM's output MLPs; a step on one stage changes only that stage's copy;
  3. one copy (FMa1) takes the same steps as probe 7's FMa_H_0.0001 form (the same parameters in the same order, the
     same Adam): its weights after three steps equal probe 7's Adapted's, bit for bit.
"""
import importlib.util
import sys

import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.set_num_threads(2)
torch.nn.Module.cuda = lambda self, *a, **k: self          # CPU only
SP = "/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad"


def load(name):
    spec = importlib.util.spec_from_file_location(name, f"{SP}/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P9, P7 = load("e084_stage_adapt_probe"), load("e084_adapt_probe")
from gsclab.fcgs_dict import SIZES, Extra  # noqa: E402
from gsclab.fcgs_memory import extra_with_y, group_bits, group_slices  # noqa: E402

torch.manual_seed(0)
extra = Extra("geo", "mlp", seed=3)
for p in extra.parameters():
    p.requires_grad_(False)
names = P9.variant_names()
assert names == ["FMa1", "FMa2", "FMa4", "Ma1", "Ma2", "Ma4"], names
for n, k, t in zip(names, (1, 2, 4, 1, 2, 4), ("FM",) * 3 + ("M",) * 3):
    st = P9.Staged(extra, n)
    assert len(st.copies) == k and st.target == t and all(c.target == t for c in st.copies), n
print("1 ok:", {n: P9.COPIES[int(n[-1])] for n in names})

n = 2048
ctx_dim, hyper_dim, channels = SIZES["geo"]
q = torch.full((n, channels), 0.5)
r = {"ctx": torch.randn(n, ctx_dim), "hyper": torch.randn(n, hyper_dim),
     "x": torch.round(torch.randn(n, channels) * 2 / q) * q, "q": q}
with torch.no_grad():
    fm4, ys = extra_with_y(extra, r)
slices = group_slices("geo")


def loss_of(copy):
    m4, s4, l4 = copy.component(ys, slices, channels)
    return group_bits(r["x"], r["q"], [(m4, s4, l4)], None).sum() / n


def flat(copy):
    return torch.cat([p.detach().reshape(-1) for p in copy.params])


st = P9.Staged(extra, "FMa2")
start = [flat(c).clone() for c in st.copies]
for c in st.copies:
    m4, s4, l4 = c.component(ys, slices, channels)
    assert max(float((a - b).abs().max()) for a, b in zip((m4, s4, l4), fm4)) == 0.0
st.at(0).step(loss_of(st.at(0)))                        # a stage-0 piece
assert not torch.equal(flat(st.copies[0]), start[0]) and torch.equal(flat(st.copies[1]), start[1])
st.at(2).step(loss_of(st.at(2)))                        # a stage-2 piece: the stages 1-3 copy
assert torch.equal(flat(st.at(1)), flat(st.at(3))) and not torch.equal(flat(st.copies[1]), start[1])
st4 = P9.Staged(extra, "Ma4")
before = [flat(c).clone() for c in st4.copies]
st4.at(3).step(loss_of(st4.at(3)))
assert [torch.equal(flat(c), b) for c, b in zip(st4.copies, before)] == [True, True, True, False]
print("2 ok: copies start as FM's fourth; a step changes only its stage's copy")

one = P9.Staged(extra, "FMa1").copies[0]
ref = P7.Adapted(extra, "FMa_H_0.0001")
for _ in range(3):
    one.step(loss_of(one))
    ref.step(loss_of(ref))
assert torch.equal(flat(one), torch.cat([p.detach().reshape(-1) for p in ref.params]))
print("3 ok: one copy takes probe 7's FMa_H_0.0001 steps bit for bit")

# 4. parking (12-18 11:40): a copy moved away and back between its steps takes the same steps (here CPU to CPU: the
# code path, the dropped gradients and the moved moments; the device move itself is a copy of the bytes, and the smoke
# test's check against probe 7 covers it on the GPU)
parked = P9.Staged(extra, "FMa2").copies[1]
kept = P9.Staged(extra, "FMa2").copies[1]
for _ in range(3):
    parked.step(loss_of(parked))
    kept.step(loss_of(kept))
    parked.park("cpu")
    assert all(p.grad is None for p in parked.params)
    assert all(set(parked.opt.state[p]) == {"step", "exp_avg", "exp_avg_sq"} for p in parked.params)
    parked.park("cpu")
assert torch.equal(flat(parked), flat(kept))
assert all(torch.equal(parked.opt.state[a][k], kept.opt.state[b][k]) for a, b in zip(parked.params, kept.params)
           for k in ("exp_avg", "exp_avg_sq", "step"))
p0 = parked.params[0]
parked.park(torch.float64)                              # the same set_data path, through a dtype instead of a device
assert parked.params[0] is p0 and p0.dtype == torch.float64 and parked.opt.state[p0]["exp_avg"].dtype == torch.float64
parked.park(torch.float32)
assert torch.equal(flat(parked), flat(kept)) and parked.opt.state[p0]["exp_avg"].dtype == torch.float32
print("4 ok: parking keeps the copy's steps, its parameters' identity and Adam's moments")
