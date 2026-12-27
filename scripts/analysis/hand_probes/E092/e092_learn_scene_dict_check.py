"""dict_check.py <stream> [rows] [file]: on the CPU, the slopes of the first rows of dev's first scene along the 64 atoms of dict_<s>.pt, a pass of 64 rows at a time: which rows make the step large"""
import math, os, sys
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
sys.path.insert(0, str(Path(__file__).parent))
import look4b as L                                                         # (e092_learn_look_coordinates.py and the class Posterior of e092_learn_look_few_steps.py)
from look4b import CT, ET, FN, Reader, whitened
from gsclab.fcgs_error_memory import unpack

s, rows = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1024
file = int(sys.argv[3]) if len(sys.argv) > 3 else 0
torch.set_num_threads(4)
FN.install()
P = L.P
here = Path(__file__).parent
trained, cfg = CT.load_readers(str(P / "outputs/E092/_probe14/R/checkpoint.pt"), ["EPADK.att"], device="cpu") if "device" in CT.load_readers.__code__.co_varnames else CT.load_readers(str(P / "outputs/E092/_probe14/R/checkpoint.pt"), ["EPADK.att"])
folder = P / "outputs/E092/_parts/R"
shared = torch.load(folder / "shared.pt", map_location="cpu", weights_only=False)
moments = torch.load(here / f"moments_{s}.pt", weights_only=True)
slopes = torch.load(here / f"slopes_{s}.pt", weights_only=True)
a, b = (whitened(m, moments, prefix, 0.03, slopes, 0.03) for m, prefix in ((trained["EPADK.att"][s].cpu(), "reader."), (shared["heads_out"][s].cpu(), "fm.")))
r = Reader(a, {"head": 1e-3, "fm": 1e-4}, CT.file_rows_of(cfg), 1e-2, 1e9, heads_out=b, graphs=False)
r.add_means([])
r.begin_stream(0, shared["q"][s])
found = torch.load(here / f"dict_{s}.pt", weights_only=True)
D, m = found["of"][64]["D"], found["of"][64]["m"]
params = [p for ps in r.clipped for p in ps]
names = {id(p): n for n, p in r.named_parameters()}
assert [names[id(p)] for p in params] == list(found["names"]), "names differ"
scene = sorted(d for d in folder.iterdir() if (d / "part.json").exists())[0]
item = ET.loaded(scene / f"{s}_{file:03d}.pt")
both, x_both = item["f"], item["x"].float()
f, x = {k: v[:rows] for k, v in item["f"].items()}, item["x"][:rows].float()
if "bare" not in f:
    f["bare"] = x.new_zeros(len(x))
hs, norms = [], []
for k in range(0, rows, 64):
    part = unpack({n: v[k: k + 64] for n, v in f.items()}, "cpu")
    for p in params:
        p.grad = None
    with torch.enable_grad():
        (r.bits(part, x[k: k + 64]).sum() * math.log(2)).backward()
    g = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    flat = torch.cat([v.flatten() for v in g])
    hs.append(-(flat @ D))
    norms.append(float(flat.norm()) / 64 / math.log(2))
h = torch.stack(hs)
z = (h.square() / (64 * m)).mean(1).sqrt()                          # 1: what the information says a pass of 64 rows should have
print("a pass of 64 rows against the size that the information gives (1 = as expected):", [round(float(v), 1) for v in z])
print("norm of a pass's mean slope (bits a row):", [round(v, 2) for v in norms])
total = h.sum(0)
c = total / (1 + rows * m)
print("all rows' step c: rms", round(float(c.square().mean().sqrt()), 2), "largest", [round(float(v), 1) for v in c.abs().topk(5).values], "atoms", c.abs().topk(5).indices.tolist())
keep = z <= 4 * z.median()
c2 = h[keep].sum(0) / (1 + int(keep.sum()) * 64 * m)
print("without the", int((~keep).sum()), "largest passes: rms", round(float(c2.square().mean().sqrt()), 2), "largest", [round(float(v), 1) for v in c2.abs().topk(5).values])


level = float((h.var(0) / (64 * m)).mean())
total, n = h.sum(0), rows
I = torch.eye(64)
centred = (h - h.mean(0)).T @ (h - h.mean(0)) * len(h) / (len(h) - 1)
raw = h.T @ h
print(f"level {level:.2f}; the eigenvalues of the passes' spread, of a row, against m's: " + ", ".join(f"{float(v):.3f}" for v in torch.linalg.eigvalsh(centred / rows).flip(0)[:6]) + " / " + ", ".join(f"{float(v):.3f}" for v in m.sort(descending=True).values[:6]))
steps = {"diag, median level": total / (1 + n * m), "diag, own level": total / (1 + n * level * m), "spread, whole": torch.linalg.solve(I + raw, total),
         "spread + diag, own level": torch.linalg.solve(I + raw + torch.diag(n * level * m), total), "centred + diag, own level": torch.linalg.solve(I + centred + torch.diag(n * level * m), total)}


@torch.no_grad()
def bits_at(c, at=rows, count=512):
    """bits of the rows after those that gave the step"""
    old = [p.detach().clone() for p in params]
    for p, v in zip(params, (D @ c).split([p.numel() for p in params])):
        p.add_(v.view_as(p))
    out = 0.0
    for k in range(at, at + count, 64):
        part = {**{a: v[k: k + 64] for a, v in both.items()}, **({} if "bare" in both else {"bare": x.new_zeros(64)})}
        out += float(r.bits(unpack(part, "cpu"), x_both[k: k + 64]).sum())
    for p, o in zip(params, old):
        p.copy_(o)
    return out


base = bits_at(torch.zeros(64))
for name, v in steps.items():
    print(f"{name}: c rms {float(v.square().mean().sqrt()):.2f}; " + ", ".join(f"x{w}: {bits_at(w * v) / base - 1:+.3%}" for w in (0.3, 1.0)))
