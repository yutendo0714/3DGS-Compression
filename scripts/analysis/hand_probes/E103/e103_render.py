"""What the corrected colours of e103_fit.py do to the pictures (E103, a look before its note): whole dev scenes decoded at a rate, every row corrected by the network from its nearest decoded rows,
rendered at the test views; beside the decoder's own colours.

    e103_render.py <out.json> <lambda> <scene prefix,...> <fit.pt> [<fit.pt> ...]        needs 4 GB of the card
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from e103_fit import D, Restorer  # noqa: E402

from gsclab import fcgs_bridge as fb  # noqa: E402
from gsclab import fcgs_render as fr  # noqa: E402
from gsclab.fcgs_final import plys_of  # noqa: E402
from gsclab.fcgs_rate_quality import views_of  # noqa: E402
from gsclab.fcgs_train import scene_id  # noqa: E402

if os.environ.get("GSCLAB_GPU_FRACTION"):
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
K = 32


def network(file: str):
    got = torch.load(file, map_location="cpu", weights_only=True)
    s = got["net"]
    net = Restorer(s["mean"], s["std"], s["error"], got["step"], got["near"], got["width"])
    net.load_state_dict(s)
    return net.to(D).eval()


@torch.no_grad()
def decoded(model, xyz, fea):
    parts = []
    for a in range(0, len(xyz), fb.STEP):
        parts.append(tuple(t.cpu() for t in fr.reconstruct(model, xyz[a: a + fb.STEP].to(D), fea[a: a + fb.STEP].to(D))))
    return tuple(torch.cat(v) for v in zip(*parts))


def neighbours(pos):
    p = pos.numpy()
    far, near = cKDTree(p).query(p, k=K + 1, workers=3)
    self_ = near == np.arange(len(p))[:, None]
    self_[~self_.any(1), -1] = True
    self_ &= np.cumsum(self_, 1) == 1
    return torch.from_numpy(near[~self_].reshape(len(p), K)), torch.from_numpy(far[~self_].reshape(len(p), K)).float()


@torch.no_grad()
def corrected(net, pos, dec, path, near, far):
    """The colours [N, 48], on the card."""
    dec, path, out = dec.to(D), path.to(D), []
    pos = pos.to(D)
    for i in torch.arange(len(pos)).split(4096):
        n = near[i].to(D)
        add = net(dec[i.to(D)], path[i.to(D)], *((dec[n], path[n], pos[n] - pos[i.to(D)][:, None], far[i].to(D)) if net.near else (None,) * 4))
        out.append(dec[i.to(D), :48] + add)
    return torch.cat(out)


@torch.no_grad()
def seen(pos, geo, colours, vs, photos, want):
    p = f = 0.0
    shown = []
    for k, (v, photo) in enumerate(zip(vs, photos)):
        r = torch.round(fr.render(pos, geo, v, colours).clamp(0, 1) * 255)
        p += fr.psnr(r / 255, photo.float() / 255) / len(vs)
        if want is None:
            shown.append(r.to(torch.uint8))
        else:
            f += ((r - want[k].float()) / 255).pow(2).mean().item() / len(vs)
    return p, f, shown


def main():
    out, lam, wanted, fits = Path(sys.argv[1]), float(sys.argv[2]), tuple(sys.argv[3].split(",")), sys.argv[4:]
    done = json.loads(out.read_text()) if out.exists() else {}
    model, nets = fb.codec(lam), {Path(f).stem: network(f) for f in fits}
    for ply in [p for p in plys_of("dev") if scene_id(p).startswith(wanted)]:
        sid, t0 = scene_id(ply)[:12], time.time()
        xyz, fea = fb.read_gaussians_cpu(ply)
        vs = views_of(ply)
        photos = [(fr.image(v, D) * 255).round().to(torch.uint8) for v in vs]
        raw, _, want = seen(xyz.to(D), fea[:, 48:].to(D), fea[:, :48].to(D), vs, photos, None)
        pos, dec, path = decoded(model, xyz, fea)
        del xyz, fea
        near, far = neighbours(pos)
        base = seen(pos.to(D), dec[:, 48:].to(D), dec[:, :48].to(D), vs, photos, want)[:2]
        rec = {"gaussians": len(pos), "views": len(vs), "uncompressed": raw, "decoded": base}
        for name, net in nets.items():
            rec[name] = seen(pos.to(D), dec[:, 48:].to(D), corrected(net, pos, dec, path, near, far), vs, photos, want)[:2]
        done.setdefault(sid, {}).setdefault(f"{lam:g}", {}).update(rec)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(done, indent=1))
        print(f"{sid} {len(pos)} lambda {lam:g}: uncompressed {raw:.3f}, decoded {base[0]:.3f} (lost {raw - base[0]:.3f}); " + "; ".join(
            f"{k} {rec[k][0] - base[0]:+.4f} dB, error against the uncompressed {100 * (rec[k][1] / base[1] - 1):+.1f} %" for k in nets) + f"; {time.time() - t0:.0f} s", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
