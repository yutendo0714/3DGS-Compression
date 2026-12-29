"""What the corrected colours of e103_fit_sets.py do to the pictures (E103, a look before its note): whole dev scenes decoded at a rate, every row corrected by the network from its decoded
neighbours, rendered at the test views; beside the decoder's own colours, and with the corrections of one path only, and with half of the correction.

    e103_render_sets.py <out.json> <lambda> <scene prefix,...> <fit.pt> [<fit.pt> ...]        needs 4 GB of the card
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from e103_fit_sets import Restorer  # noqa: E402
from e103_rows_sets import D, nearest, sets  # noqa: E402

from gsclab import fcgs_bridge as fb  # noqa: E402
from gsclab import fcgs_render as fr  # noqa: E402
from gsclab.fcgs_final import plys_of  # noqa: E402
from gsclab.fcgs_rate_quality import views_of  # noqa: E402
from gsclab.fcgs_train import scene_id  # noqa: E402


def network(file: str):
    got = torch.load(file, map_location="cpu", weights_only=True)
    s = got["net"]
    net = Restorer(s["mean"], s["std"], s["error"], got["step"], got["sets"], got["width"], masked=got.get("masked", False))
    net.load_state_dict(s)
    return net.to(D).eval()


@torch.no_grad()
def decoded(model, xyz, fea):
    parts = []
    for a in range(0, len(xyz), fb.STEP):
        parts.append(tuple(t.cpu() for t in fr.reconstruct(model, xyz[a: a + fb.STEP].to(D), fea[a: a + fb.STEP].to(D))))
    return tuple(torch.cat(v) for v in zip(*parts))


@torch.no_grad()
def corrections(net, pos, dec, path, near, far):
    """[N, 48], on the card."""
    dec, path, pos, out = dec.to(D), path.to(D), pos.to(D), []
    for i in torch.arange(len(pos)).split(2048):
        at = i.to(D)
        if net.sets:
            n = near[i].to(D).long()
            out.append(net(dec[at], path[at], dec[n], path[n], pos[n] - pos[at][:, None], far[i].to(D)))
        else:
            out.append(net(dec[at], path[at]))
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
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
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
        t1 = time.time()
        points, every = pos.numpy(), np.arange(len(pos))
        first = nearest(points, every, every)
        if any(net.sets and (set(net.sets) - {0} or not net.masked) for net in nets.values()):
            near, far = sets(points, dec[:, 49:52].max(1).values.numpy() / np.log(2), ~path.numpy(), every, first)
        else:                                                           # (the other sets are not read: the first stands for them)
            near, far = (np.concatenate([v] * 3, 1) for v in first)
        near, far = torch.from_numpy(near).int(), torch.from_numpy(far).float()
        del first
        t2 = time.time()
        show = lambda colours: seen(pos.to(D), dec[:, 48:].to(D), colours, vs, photos, want)[:2]                                    # noqa: E731
        base = show(dec[:, :48].to(D))
        rec = {"gaussians": len(pos), "views": len(vs), "uncompressed": raw, "decoded": base}
        for name, net in nets.items():
            add, own, fea_ = corrections(net, pos, dec, path, near, far), dec[:, :48].to(D), path[:, None].to(D)
            rec[name] = {"all": show(own + add), "half": show(own + 0.5 * add), "fea": show(own + add * fea_), "feq": show(own + add * ~fea_), "DC": show(torch.cat([own[:, :3] + add[:, :3], own[:, 3:]], 1))}
            del add, own, fea_
        done.setdefault(sid, {}).setdefault(f"{lam:g}", {}).update(rec)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(done, indent=1))
        print(f"{sid} {len(pos)} lambda {lam:g}: uncompressed {raw:.3f}, decoded {base[0]:.3f} (lost {raw - base[0]:.3f}); neighbours {t2 - t1:.0f} s, in all {time.time() - t0:.0f} s", flush=True)
        for k in nets:
            print(f"    {k}: " + "; ".join(f"{w} {v[0] - base[0]:+.4f} dB ({100 * (v[1] / base[1] - 1):+.1f} %)" for w, v in rec[k].items()), flush=True)
        del near, far, pos, dec, path
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
