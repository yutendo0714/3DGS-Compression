"""Which of SPZ's roundings costs the pictures what: the scene with one attribute as the format gives it back and the others untouched, then with all of them (gsclab.spz_base.restored; the views and
measures of E094's pictures). With a <finer> also the harmonics in steps half as wide (sh1Bits 6, shRestBits 5) and a quarter (7, 6), the rest as by default.

    e100_quality_by_attribute.py <out.json> <scene prefix> [scene set, default dev]          (a guest of the card: 3 GB)"""
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from gsclab import fcgs_bridge as fb  # noqa: E402
from gsclab import fcgs_rate_quality as RQ  # noqa: E402
from gsclab import fcgs_render as fr  # noqa: E402
from gsclab import fcgs_without_fm as WF  # noqa: E402
from gsclab import spz_base as SB  # noqa: E402
from gsclab.fcgs_train import scene_id  # noqa: E402

out, prefix, name = Path(sys.argv[1]), sys.argv[2], (sys.argv[3:] or ["dev"])[0]
if os.environ.get("GSCLAB_GPU_FRACTION"):
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
ply, = [p for p in WF.plys_of(name) if scene_id(p).startswith(prefix)]
xyz, fea = fb.read_gaussians_cpu(ply)
views = RQ.views_of(ply)
default = SB.BUCKET.copy()
got = SB.symbols(xyz.numpy(), fea.numpy())
at, back = SB.restored(got)
PARTS = {"colour, constant": slice(0, 3), "colour, degree 1": slice(3, 12), "colour, degrees 2 and 3": slice(12, 48), "opacity": slice(48, 49), "scales": slice(49, 52), "rotation": slice(52, 56)}
cases = {"uncompressed": (xyz, fea), "positions": (at, fea)}
for k, sl in PARTS.items():
    one = fea.clone()
    one[:, sl] = back[:, sl]
    cases[k] = (xyz, one)
cases["all"] = (at, back)
for finer in (2, 4):
    SB.BUCKET[:] = default // finer
    cases[f"all, harmonics in steps {finer} times finer"] = SB.restored(SB.symbols(xyz.numpy(), fea.numpy()))
SB.BUCKET[:] = default
rec = {"scene": scene_id(ply), "gaussians": len(xyz), "views": len(views), "psnr": {}, "ssim": {}}
for k, (x, f) in cases.items():
    t0 = time.time()
    with torch.no_grad():
        shown = fr.pictures(x.cuda(), f[:, 48:56].cuda(), views, f[:, :48].cuda())
        torch.cuda.empty_cache()
        s = fr.scores(shown, views)
    torch.cuda.empty_cache()
    rec["psnr"][k], rec["ssim"][k] = s["psnr"], s["ssim"]
    print(f"{k:45} PSNR {s['psnr']:.3f} ({s['psnr'] - rec['psnr']['uncompressed']:+.3f}) SSIM {s['ssim']:.4f}, {time.time() - t0:.0f} s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
