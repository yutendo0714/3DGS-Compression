"""The training step of the memory line (arm M) as it is, against value-neutral variants, in turn in one process:
A as is; B fea's 240 dead channels (every symbol 0) left out of the keys' input and given one kernel instead of 16 copies at the same
place; C pieces of 4,096 rows; D both. Values compared on the first batch. Args: cap_gb rounds"""
import math, sys, time
import torch
from torch import nn
from gsclab import fcgs_memory_train as mt
from gsclab.fcgs_dict import STREAMS
from gsclab.fcgs_error_memory import LIVE
from gsclab.fcgs_memory import STATS, group_bits, group_slices
from gsclab.fcgs_train import scene_id, splits

torch.cuda.set_per_process_memory_fraction(float(sys.argv[1]) / 23.99)
cfg = mt.load_config("/workspace/3DGS-Compression/configs/fcgs/e084.yaml", ["arm=M", "seed=0"])
model, extras = mt.base(0)
heads = mt.heads_of("M", 0, cfg)
small = [p for p in splits()["dev"] if scene_id(p).startswith("23a1c81013")]
buf = mt.MemoryBuffer(small, 1, 0, cfg["keep"], "M", cfg["candidates"])
buf.refresh(model, extras)
buf.start(cfg["batch"], torch.Generator().manual_seed(0), pin=True)
trainable = [q for h in heads.values() for q in h.parameters()]
opt = torch.optim.Adam(trainable, lr=cfg["lr"])
live = torch.tensor(LIVE["fea"], device="cuda")
SL = group_slices("fea")
ins = [torch.tensor([c - s.start for c in LIVE["fea"] if s.start <= c < s.stop], device="cuda") for s in SL]
outs = [torch.tensor([c - s.start for c in range(s.start, s.stop) if c not in LIVE["fea"]], device="cuda") for s in SL]
places = [torch.tensor([i for i, c in enumerate(LIVE["fea"]) if s.start <= c < s.stop], device="cuda") for s in SL]


def feats_live(rows, sl):
    out = {k: rows[k][sl].cuda(non_blocking=True) for k in ("offsets", "logd", "log_d2_1", "gap", "valid", "stage")}
    out["steps"] = rows["csteps_live"][sl].cuda(non_blocking=True).float()
    return out


def bits_live(head, base, r, f):
    """rows_bits for fea with the dead channels apart."""
    comps, ys = base
    n = ys[0].shape[0]
    gap = nn.functional.one_hot(f["gap"].long(), 3).float()
    x_in = torch.cat([f["steps"], f["offsets"], f["logd"][..., None], gap], -1)
    first = head.key[0]
    cols = torch.cat([live, torch.arange(256, first.weight.shape[1], device="cuda")])
    keys = head.key[2](head.key[1](nn.functional.linear(x_in, first.weight[:, cols], first.bias))).view(n, head.k, head.heads, head.key_dim)
    q = r["q"][0]
    total = 0
    stage = nn.functional.one_hot((f["stage"].long() - 1).clamp(0, 2), 3).float()
    for j, sl in enumerate(SL):
        y = ys[j]
        w_all = head.attention(y, keys, f["logd"])
        w, top = torch.topk(w_all, head.components, dim=1)
        w = w / w.sum(-1, keepdim=True)
        ent = -(w_all * torch.log(w_all.clamp_min(1e-30))).sum(-1, keepdim=True)
        stats = torch.cat([ent, w_all.max(-1, keepdim=True).values, f["log_d2_1"][:, None] / 10.0, stage], -1)
        width = (nn.functional.softplus(head.width_head(y)) + 1e-3) * q[sl]
        logit = head.logit_head(torch.cat([y, stats], -1))
        logit = torch.where(f["valid"][:, None], logit, torch.full_like(logit, -1e9))
        x, qq = r["x"][:, sl], r["q"][:, sl]
        for at, is_live in ((ins[j], True), (outs[j], False)):
            sub = [(m[:, sl][:, at], s[:, sl][:, at], l[:, sl][:, at]) for m, s, l in comps]
            if is_live:
                v = f["steps"][:, :, places[j]] * q[sl][at]
                means = torch.gather(v, 1, top[..., None].expand(n, head.components, len(at)))
                mem = (means, width[:, at], logit[:, at], torch.log(w.clamp_min(1e-30)))
            else:
                mem = (x.new_zeros(n, 1, len(at)), width[:, at], logit[:, at], x.new_zeros(n, 1))
            total = total + group_bits(x[:, at], qq[:, at], sub, mem).sum(-1)
    return total


def step(chunk, dead, rows=None, grads=False):
    if rows is None:
        rows, gaussians = buf.next()
    else:
        rows, gaussians = rows
    if dead and "csteps_live" not in rows["fea"]:
        c = rows["fea"]["csteps"]
        rows["fea"]["csteps_live"] = c[..., list(LIVE["fea"])].pin_memory()
    opt.zero_grad(set_to_none=True)
    sums = torch.zeros(3, dtype=torch.float64, device="cuda")
    for si, s in enumerate(STREAMS):
        rb = rows[s]
        n = rb["x"].shape[0]
        r_all = mt.rows_of(rb, slice(0, n), "cuda")
        comps_all, ys_all = mt.base_components(model, extras[s], s, r_all)
        for a in range(0, n, chunk):
            sl = slice(a, min(a + chunk, n))
            r = {k: v[sl] for k, v in r_all.items()}
            base = ([tuple(t[sl] for t in c) for c in comps_all], [y[sl] for y in ys_all])
            if dead and s == "fea":
                b = bits_live(heads[s], base, r, feats_live(rb, sl)).sum() / gaussians
            else:
                b = mt.rows_bits(model, extras[s], heads[s], s, r, mt.feats_of(rb, sl, "cuda"), base=base).sum() / gaussians
            b.backward()
            sums[si] += b.detach().double() * gaussians
    got = sums.cpu()
    torch.nn.utils.clip_grad_norm_(trainable, 1e9 if grads else cfg["clip"], error_if_nonfinite=True)
    if grads:
        return got, [p.grad.clone() for p in trainable]
    opt.step()


rows = buf.next()
print("fea candidates' dead channels all 0:", bool((rows[0]["fea"]["csteps"][..., [c for c in range(256) if c not in LIVE["fea"]]] == 0).all()), flush=True)
VAR = {"A": (2048, False), "B": (2048, True), "C": (4096, False), "D": (4096, True)}
VAR = {k: v for k, v in VAR.items() if k in sys.argv[3]}
for _ in range(3):
    step(2048, False)
ref = step(2048, False, rows, True)
for name, v in VAR.items():
    got = step(*v, rows, True)
    print(name, "bits off (relative)", [f"{abs(float(a - b)) / float(b):.1e}" for a, b in zip(got[0], ref[0])],
          "largest gradient difference / its largest entry", f"{max((float((a - b).abs().max()) / max(float(b.abs().max()), 1e-30)) for a, b in zip(got[1], ref[1])):.1e}", flush=True)
times = {k: [] for k in VAR}
for _ in range(int(sys.argv[2])):
    for name, v in VAR.items():
        step(*v)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(2):
            step(*v)
        torch.cuda.synchronize()
        times[name].append((time.perf_counter() - t) / 2)
for k, v in times.items():
    print(k, "s a step:", " ".join(f"{x:.2f}" for x in v), f"mean {sum(v) / len(v):.3f}", flush=True)
print("peak", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GiB")
buf.close()
