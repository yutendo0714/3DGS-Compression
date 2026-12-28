"""What the learner is taught with, in the quick codec against the measurement (gsclab.fcgs_final): the features and symbols of every file of the first N rows of a dev scene, item by item (the first
1,024 rows of a file). The codec's side writes them down, the measurement's compares its own with them.

    e093_follow_compare.py codec|measure <rows> <folder>"""
import json, os, sys
from pathlib import Path
import torch, yaml
sys.path.insert(0, "/workspace/3DGS-Compression/src")
from gsclab import fcgs_replay as RP, fcgs_train as TR
side, rows, folder = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
folder.mkdir(parents=True, exist_ok=True)
sid = "23a1c8101358792d8dd7685aca7d10269b704e9874989a2178890cdfcabbfe03"
FEW = 1024                                                               # rows kept of a file
count, plain, worst = {}, RP.ReplayingReader._file, {}
def taught(self, f, x):
    s = self.reader.stream
    k = count[s] = count.get(s, -1) + 1
    here = {**{a: v[:FEW].detach().cpu().clone() for a, v in f.items()}, "_x": x[:FEW].detach().cpu().clone(), "_rows": torch.tensor(len(x)), "_steps": torch.tensor(self.steps)}
    path = folder / f"{s}_{k}.pt"
    if side == "codec":
        torch.save(here, path)
    else:
        there = torch.load(path, weights_only=True)
        for a in sorted(set(here) | set(there)):
            if a not in here or a not in there:
                print(s, k, a, "only in the", "measurement" if a in here else "codec", flush=True)
                continue
            u, v = here[a].double(), there[a].double()
            d = float((u - v).abs().max()) if u.shape == v.shape else float("nan")
            size = float(u.abs().max())
            worst.setdefault((s, a), []).append((d, size))
            if not d <= 2e-2 * max(size, 1):
                print(f"{s} file {k} ({len(x)} rows): {a} differs by up to {d:.3g} (largest value {size:.3g}; rows {float((u != v).flatten(1).any(1).float().mean()) if u.dim() > 1 else float((u != v).float().mean()):.3f})", flush=True)
    return plain(self, f, x)
RP.ReplayingReader._file = taught
cfg = yaml.safe_load(open("/workspace/3DGS-Compression/configs/fcgs/e098.yaml"))
if side == "codec":
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    from gsclab import fcgs_bridge as fb, fcgs_quick_codec as Q, fcgs_times as T
    from gsclab.fcgs_combined_train import plys_of
    ply = {TR.scene_id(p): p for p in plys_of("dev")}[sid]
    xyz, fea = (t[:rows] for t in fb.read_gaussians_cpu(ply))
    way = T.Quick({**cfg, "way": "learning"})
    with torch.no_grad():
        data, size, *_ = way.write(way.cut(xyz, fea))
    print("learning", size, {k: v for k, v in Q.unpack(data)["ledger"].items() if k in ("fea", "feq", "geo", "total")}, flush=True)
else:
    from gsclab import fcgs_final as FF
    ply, read = {TR.scene_id(p): p for p in FF.SETS("dev")}[sid], FF.READ
    FF.SETS = lambda name: [ply]
    def cut(p, device="cuda"):
        xyz, fea, _ = read(p, device=device)
        return xyz[:rows].clone(), fea[:rows].clone(), 1
    FF.READ = cut
    name = cfg["arms"]["learning"].partition(".")[2]
    out = folder / "measure"
    FF.main(["/workspace/3DGS-Compression/configs/fcgs/e093.yaml", f"data.model_path={out}", "mode=scenes", "seed=0", "memory=R", "scene_set=dev", f"arms={name}", f"coded={name}", "share=0",
             "checkpoint=/workspace/3DGS-Compression/outputs/E093/head/seed0/checkpoint.pt"])
    for (s, a), v in sorted(worst.items()):
        print(f"{s} {a}: largest difference {max(d for d, _ in v):.3g} (largest value {max(z for _, z in v):.3g})", flush=True)
print(side, "files", {s: k + 1 for s, k in count.items()}, flush=True)
