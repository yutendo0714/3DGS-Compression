"""Do the errors of the decoded colours add up like independent ones in a picture? (E103, a look before its note.) A row's error counts sum_pixels w^2 if the errors of the rows that share a pixel
have nothing to do with each other; if neighbours err in the same direction, the picture's error is larger than the sum of the rows'. The answer says whether a network taught row by row learns what
the pictures need. Geometry as decoded; training views.

    e103_do_errors_add.py <out.json> <scene prefix,...> <lambda,...> [<fit.pt of e103_fit_sets.py>, ...]        needs 4 GB of the card
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from e103_fit_sets import harmonics  # noqa: E402
from e103_render_sets import corrections, network  # noqa: E402
from e103_rows_sets import D, decoded, nearest, sets  # noqa: E402

from gsclab import dl3dv_imgs as di  # noqa: E402
from gsclab import fcgs_bridge as fb  # noqa: E402
from gsclab import fcgs_render as fr  # noqa: E402
from gsclab.fcgs_final import plys_of  # noqa: E402
from gsclab.fcgs_train import scene_id  # noqa: E402

if os.environ.get("GSCLAB_GPU_FRACTION"):
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
out, wanted, lams, fits = Path(sys.argv[1]), tuple(sys.argv[2].split(",")), [float(v) for v in sys.argv[3].split(",")], sys.argv[4:]
done = json.loads(out.read_text()) if out.exists() else {}
C0 = 0.28209479177387814


def measured(pos, geo, own, wrong: dict, views, path) -> dict:
    """{name: [the pictures' squared error, the sum of the rows' own, that of the fea path's rows alone (picture, rows), of the feq path's]} over the views, for colours own + wrong."""
    got, gen = {k: np.zeros(6) for k in wrong}, torch.Generator(D).manual_seed(0)
    for v in views:
        dc = torch.zeros(len(pos), 48, device=D, requires_grad=True)
        flat = fr.render(pos, geo, v, dc)
        w2 = 0
        for _ in range(2):                                              # (two draws of signs)
            sign = torch.randint(0, 2, flat.shape, generator=gen, device=D).float() * 2 - 1
            w2 = w2 + torch.autograd.grad((flat * sign).sum(), dc, retain_graph=True)[0][:, :3].pow(2).mean(1) / C0 ** 2 / 2
        del dc, flat
        eye = fr.matrices(v, D)[2]
        with torch.no_grad():
            base = fr.render(pos, geo, v, own)
            for name, e in wrong.items():
                for j, rows in enumerate((None, path, ~path)):
                    x = e if rows is None else e * rows[:, None]
                    got[name][2 * j] += (fr.render(pos, geo, v, own + x) - base).double().pow(2).sum().item()
                    s = 0.0
                    for i in torch.arange(len(pos), device=D).split(200000):
                        y = harmonics(pos[i], eye.expand(len(i), 1, 3))[:, 0]
                        true = torch.einsum("nk,nkc->nc", y, own[i].view(-1, 16, 3)) + 0.5
                        seen = (true + torch.einsum("nk,nkc->nc", y, x[i].view(-1, 16, 3))).clamp_min(0) - true.clamp_min(0)       # (a colour below 0 is drawn as 0)
                        s += (seen.double().pow(2).sum(1) * w2[i]).sum().item()
                    got[name][2 * j + 1] += s
    return {k: v.tolist() for k, v in got.items()}


for ply in [p for p in plys_of("dev") if scene_id(p).startswith(wanted)]:
    sid = scene_id(ply)[:12]
    xyz, fea = fb.read_gaussians_cpu(ply)
    views = fr.views(di.scene_dir(ply.parents[3].name, scene_id(ply)), "train")
    views = views[:: max(1, len(views) // 24)][: 24]
    for lam in lams:
        pos, dec, own, path = decoded(fb.codec(lam), xyz, fea)
        wrong = {"decoded": (dec - own)[:, :48].to(D)}
        nets = {Path(f).stem: network(f) for f in fits if f"_{lam:g}." in f}
        if nets:
            points, every = pos.numpy(), np.arange(len(pos))
            first = nearest(points, every, every)
            if any(net.sets and (set(net.sets) - {0} or not net.masked) for net in nets.values()):
                near, far = sets(points, dec[:, 49:52].max(1).values.numpy() / np.log(2), ~path.numpy(), every, first)
            else:
                near, far = (np.concatenate([v] * 3, 1) for v in first)
            near, far = torch.from_numpy(near).int(), torch.from_numpy(far).float()
            for name, net in nets.items():
                wrong[name] = corrections(net, pos, dec, path, near, far) + wrong["decoded"]
        rec = measured(pos.to(D), dec[:, 48:].to(D), own[:, :48].to(D), wrong, views, path.to(D))
        done.setdefault(sid, {})[f"{lam:g}"] = rec
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(done, indent=1))
        for name, v in rec.items():
            print(f"{sid} {lam:g} {name}: the pictures' error / the rows' own sum: all {v[0] / v[1]:.2f}, fea path {v[2] / v[3]:.2f}, feq path {v[4] / v[5]:.2f}; "
                  f"against the decoded: pictures {100 * (v[0] / rec['decoded'][0] - 1):+.1f} %, rows {100 * (v[1] / rec['decoded'][1] - 1):+.1f} %; fea alone {100 * (v[2] / rec['decoded'][2] - 1):+.1f} %, "
                  f"{100 * (v[3] / rec['decoded'][3] - 1):+.1f} %", flush=True)
        del pos, dec, own, path, wrong
        torch.cuda.empty_cache()
