"""Where the loss of a decoded scene's pictures comes from (a look before E103 is written): FCGS's decoded Gaussians with one group of numbers after the other put back as it was before the
quantisation, rendered at the scene's test views. The decoder knows more about a value than its step says: what the neighbours show. This look says how much there is to win by giving values back better,
without a bit: for the colours of the two paths (fea: through the autoencoder; feq: quantised as they are), and for opacity, scale and rotation.

    e103_where_the_loss_is.py <out.json> <scene prefix,...> [<lambda,...>]        needs 3 GB of the card; scenes are kept as they are done
"""
import json
import os
import sys
from pathlib import Path

import torch

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_render as fr
from gsclab.fcgs_final import plys_of
from gsclab.fcgs_rate_quality import views_of
from gsclab.fcgs_train import scene_id

if os.environ.get("GSCLAB_GPU_FRACTION"):
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
out, wanted = Path(sys.argv[1]), sys.argv[2].split(",")
lams = [float(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "0.0004,0.0016,0.0001").split(",")]
done = json.loads(out.read_text()) if out.exists() else {}
D = "cuda"


@torch.no_grad()
def both(model, xyz, fea):
    """The scene as it is decoded, and its own numbers in the same order: positions, decoded [N, 56], original [N, 56], the rows of the fea path."""
    from model.gpcc_utils import sorted_orig_voxels

    parts = []
    for a in range(0, len(xyz), fb.STEP):
        x, f = xyz[a: a + fb.STEP].to(D), fea[a: a + fb.STEP].to(D)
        pos, dec, mask = fr.reconstruct(model, x, f)
        x, f = sorted_orig_voxels(x, f)
        torch.manual_seed(1)
        order = torch.randperm(len(x))
        assert torch.equal(x[order], pos)
        parts.append((pos, dec, f[order], mask))
    return tuple(torch.cat(v) for v in zip(*parts))


@torch.no_grad()
def measured(pos, fea, vs, photos, want):
    """PSNR against the photographs (8-bit pictures, as E094) and against the uncompressed scene's rendering; averages over the views."""
    p = f = 0.0
    shown = []
    for v, photo in zip(vs, photos):
        r = torch.round(fr.render(pos, fea, v).clamp(0, 1) * 255)
        p += fr.psnr(r / 255, photo.float() / 255) / len(vs)
        if want is None:
            shown.append(r.to(torch.uint8))
        else:
            f += ((r - want[len(shown)].float()) / 255).pow(2).mean().item() / len(vs)
            shown.append(None)
    return {"psnr": p, "mse_to_uncompressed": f if want is not None else 0.0}, shown


for ply in [p for p in plys_of("dev") if scene_id(p).startswith(tuple(wanted))]:
    sid = scene_id(ply)
    if set(done.get(sid, {})) >= {f"{lam:g}" for lam in lams}:
        continue
    xyz, fea = fb.read_gaussians_cpu(ply)
    vs = views_of(ply)
    photos = [(fr.image(v, D) * 255).round().to(torch.uint8) for v in vs]
    raw, want = measured(xyz.to(D), fea.to(D), vs, photos, None)
    rec = {"gaussians": len(xyz), "views": len(vs), "uncompressed": raw["psnr"]}
    for lam in lams:
        model = fb.codec(lam)
        pos, dec, own, m = both(model, xyz, fea)
        put = lambda rows, cols: torch.where(rows[:, None] & cols[None], own, dec)                                                 # noqa: E731
        cols = torch.arange(56, device=D)
        every, colour = torch.ones_like(m), cols < 48
        kinds = {"decoded": (every, cols < 0), "nothing coded but the positions": (every, cols >= 0), "colours put back": (every, colour), "fea path's colours put back": (m, colour),
                 "feq path's colours put back": (~m, colour), "geometry put back": (every, ~colour), "opacity put back": (every, cols == 48),
                 "scales put back": (every, (cols > 48) & (cols < 52)), "rotation put back": (every, cols > 51)}
        got = {k: measured(pos, put(*v), vs, photos, want)[0] for k, v in kinds.items()}                                          # (one table at a time)
        square = lambda x, r, a, b: sum(x(i)[:, a: b].double().pow(2).sum().item() for i in r.nonzero()[:, 0].split(100000)) / max(1, int(r.sum()))         # noqa: E731
        degrees = ((0, 3), (3, 12), (12, 27), (27, 48))
        got["colour errors"] = {k: {"rows": int(r.sum()), "mean square by degree": [square(lambda i: own[i] - dec[i], r, a, b) for a, b in degrees],
                                    "energy by degree": [square(lambda i: own[i], r, a, b) for a, b in degrees]} for k, r in (("fea", m), ("feq", ~m))}
        rec[f"{lam:g}"] = got
        base = got["decoded"]
        print(f"{sid[:12]} {len(xyz)} lambda {lam:g}: uncompressed {raw['psnr']:.3f}, decoded {base['psnr']:.3f}; put back: " + ", ".join(
            f"{k.split(' put')[0]} {v['psnr'] - base['psnr']:+.3f} ({100 * (v['mse_to_uncompressed'] / base['mse_to_uncompressed'] - 1):+.0f} %)" for k, v in got.items() if "put back" in k), flush=True)
        del model, pos, dec, own, m, kinds
        torch.cuda.empty_cache()
    done[sid] = rec
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(done, indent=1))
    tmp.replace(out)
print("done", flush=True)
