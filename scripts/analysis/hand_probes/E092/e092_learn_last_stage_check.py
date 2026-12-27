"""last_check.py <stream> [rows]: on the CPU, the learner of the last stage only against the whole one: the same bits at the start, how much of the slopes the last stage's own path holds, the time
of a pass"""
import os, sys, time
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
sys.path.insert(0, str(Path(__file__).parent))
import look8 as L
from look8 import CT, ET, FN, lastly
from gsclab.fcgs_error_memory import unpack

s, rows = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 128
torch.set_num_threads(4)
FN.install()
trained, cfg = CT.load_readers(str(L.P / "outputs/E092/_probe14/R/checkpoint.pt"), ["EPADK.att"], device="cpu")
folder = L.P / "outputs/E092/_parts/R"
shared = torch.load(folder / "shared.pt", map_location="cpu", weights_only=False)
scene = sorted(d for d in folder.iterdir() if (d / "part.json").exists())[0]
item = ET.loaded(scene / f"{s}_100.pt" if s != "feq" else scene / "feq_060.pt")
f, x = {k: v[:rows] for k, v in item["f"].items()}, item["x"][:rows].float()
f = unpack({**f, **({} if "bare" in f else {"bare": x.new_zeros(rows)})}, "cpu")
out = {}
for name in ("whole", "last"):
    head = trained["EPADK.att"][s].cpu()
    r = L.Reader(lastly(head) if name == "last" else head, {"head": 1e-3, "fm": 1e-4}, CT.file_rows_of(cfg), float(cfg["constants_lr"]), 1e9, heads_out=shared["heads_out"][s].cpu(), graphs=False)
    r.late = name == "last"
    r.add_means([])
    r.begin_stream(0, shared["q"][s])
    for _ in range(2):
        for ps in r.clipped:
            for p in ps:
                p.grad.zero_()
        t0 = time.time()
        with torch.enable_grad():
            b = r.bits(f, x)
            t1 = time.time()
            (b.sum() / rows).backward()
        t2 = time.time()
    grads = {n.replace("reader.", ""): p.grad.clone() for n, p in r.named_parameters() if p.requires_grad}
    out[name] = (b.detach(), grads, t1 - t0, t2 - t1)
    print(f"{s} {name}: {float(b.sum() / rows):.4f} bits a row, {sum(g.numel() for g in grads.values()):,} numbers learn, forward {t1 - t0:.2f} s, backward {t2 - t1:.2f} s")
    with torch.no_grad():
        t0 = time.time()
        r.bits(f, x)
        print(f"   forward without gradients {time.time() - t0:.2f} s")
print("bits apart at the start:", float((out["whole"][0] - out["last"][0]).abs().max()))
for n, g in out["last"][1].items():
    w = out["whole"][1][n]
    if g.numel() > 200:
        print(f"   {n:22s} cosine {float((g * w).sum() / (g.norm() * w.norm()).clamp_min(1e-30)):+.3f}, size against the whole slope {float(g.norm() / w.norm().clamp_min(1e-30)):.3f}")
