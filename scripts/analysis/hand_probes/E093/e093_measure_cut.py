"""The measurement's (gsclab.fcgs_final) coder's bits of the still and the learning head on the first N rows of a dev scene, to be put beside the quick codec's file of the same rows.

    e093_measure_cut.py <rows> <out folder> [the scene's first letters]      (without them dev's first scene, which scripts/train/queue_E093.sh writes its real file of)"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, "/workspace/3DGS-Compression/src")
import yaml
from gsclab import fcgs_final as FF, fcgs_train as T
rows, out = int(sys.argv[1]), Path(sys.argv[2])
ply = [p for p in FF.SETS("dev") if T.scene_id(p).startswith(sys.argv[3] if len(sys.argv) > 3 else "")][0]
print(ply, flush=True)
read = FF.READ
FF.SETS = lambda name: [ply]
def cut(p, device="cuda"):
    xyz, fea, _ = read(p, device=device)
    return xyz[:rows].clone(), fea[:rows].clone(), 1
FF.READ = cut
arms = yaml.safe_load(open("/workspace/3DGS-Compression/configs/fcgs/e098.yaml"))["arms"]
names = ",".join(a.partition(".")[2] for a in arms.values())
FF.main(["/workspace/3DGS-Compression/configs/fcgs/e093.yaml", f"data.model_path={out}", "mode=scenes", "seed=0", "memory=R", "scene_set=dev", f"arms={names}", f"coded={names}", "share=0",
         "checkpoint=/workspace/3DGS-Compression/outputs/E093/head/seed0/checkpoint.pt"])
rec = list(json.loads((out / "results.json").read_text())["fcgs"]["scenes"].values())[0]
for s in ("fea", "feq", "geo"):
    print(rows, s, {k.replace("VPADKGL.att+AT", "head")[:12] or k: round(v / 8) for k, v in rec[s]["coded"].items()}, flush=True)
