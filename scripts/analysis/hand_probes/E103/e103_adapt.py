"""Does the restoring network get better by learning inside the scene, without a bit? (E103, a look before its note.) The decoder has the feq path's rows all but exactly. Sent through FCGS's own fea path
(known networks) they give pairs of a damaged and a true colour, of the very scene that is decoded, with the neighbours that the decoder sees. The network goes on learning on them, drawn by what a row
counts in some training views' pictures (their cameras would have to be sent: 7 numbers a view); then it corrects the fea path's rows; the feq path's keep the shared network's corrections.

    e103_adapt.py <folder of e103_scenes.py's dev> <out.json> <fit.pt> <steps> <rate of learning> [<scene prefix,...>]        needs 4 GB of the card

Environment: FRESH=1: the network begins untaught (its corrections are 0), with the fit's units only: what the scene alone teaches. WEIGH=plain: no camera is known: a row counts by its opacity and the
area of its two longer axes, and its colour is read in 16 random directions.
"""
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from e103_fit_pictures import Scene  # noqa: E402
from e103_fit_sets import D, Restorer, harmonics  # noqa: E402

from gsclab import fcgs_bridge as fb  # noqa: E402
from gsclab import fcgs_render as fr  # noqa: E402


def through_the_fea_path(model, rows):
    """[n, 48]: the colours that FCGS's fea path would give back for the rows [n, 56] (as gsclab.fcgs_render.reconstruct computes them)."""
    latent = torch.round(model.Encoder_fea(rows) / model.Q) * model.Q
    x = model.Decoder_fea(latent)
    return torch.cat([model.head_f_dc(x), model.head_f_rst(x)], -1)


def counted(s: Scene, views):
    """[N, V]: what an error of a row's colour counts in each view (e103_rows_sets.counted), from the decoded geometry."""
    out, gen = torch.empty(len(s.pos), len(views), device=D), torch.Generator(D).manual_seed(0)
    for j, v in enumerate(views):
        dc = torch.zeros(len(s.pos), 48, device=D, requires_grad=True)
        flat = fr.render(s.pos, s.geo, v, dc)
        out[:, j] = torch.autograd.grad((flat * (torch.randint(0, 2, flat.shape, generator=gen, device=D).float() * 2 - 1)).sum(), dc)[0][:, :3].pow(2).mean(1)
    return out


def counted_plain(s: Scene, V: int = 16):
    """The same without any camera: the square of opacity x area (what a Gaussian gives to the picture of a camera at a fixed distance)."""
    g = s.geo.float()
    long = g[:, 1:4].sort(1).values[:, 1:].sum(1)
    w = (torch.sigmoid(g[:, 0]).double() * torch.exp(long.double())).pow(2)
    return (w / w.mean()).float()[:, None].expand(-1, V) / V


def main():
    fresh, plainly = os.environ.get("FRESH", "0") == "1", os.environ.get("WEIGH", "views") == "plain"
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    folder, out, fit, steps, lr = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
    wanted = tuple(sys.argv[6].split(",")) if len(sys.argv) > 6 else ("",)
    got = torch.load(fit, map_location="cpu", weights_only=True)
    shared = Restorer(got["net"]["mean"], got["net"]["std"], got["net"]["error"], got["step"], got["sets"], got["width"], masked=got.get("masked", False))
    shared.load_state_dict(got["net"])
    shared.to(D).eval()
    done = json.loads(out.read_text()) if out.exists() else {}
    for file in [f for f in sorted(folder.glob("*.pt")) if f.name.startswith(wanted)]:
        t0 = time.time()
        s = Scene(file, "train", got["sets"]).up()
        lam = torch.load(file, map_location="cpu", weights_only=True, mmap=True)["lambda"]
        model = fb.codec(lam)
        views = s.views[:: max(1, len(s.views) // 16)][: 16]
        eyes = torch.stack([fr.matrices(v, D)[2] for v in views])
        w = counted_plain(s) if plainly else counted(s, views)
        feq = (~s.fea).nonzero()[:, 0]
        with torch.no_grad():
            hurt = torch.cat([through_the_fea_path(model, s.dec[i].float()) for i in feq.split(65536)])
        chance = w[feq].sum(1).sqrt().double().cumsum(0)
        net = copy.deepcopy(shared).train()
        if fresh:
            torch.manual_seed(0)
            new = Restorer(got["net"]["mean"], got["net"]["std"], got["net"]["error"], got["step"], got["sets"], got["width"], masked=got.get("masked", False))
            net.load_state_dict(new.state_dict())
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
        gen, curve = torch.Generator(D).manual_seed(0), []
        yes = torch.ones(2048, dtype=torch.bool, device=D)

        def loss_of(n, j):
            """The drawn colours' squared error of the network n on the pairs j, and the damaged colours' own."""
            i = feq[j]
            near = s.near[i].long()
            off = s.pos[near] - s.pos[i][:, None]
            row = torch.cat([hurt[j], s.dec[i, 48:].float()], 1)
            new = hurt[j] + n(row, yes[: len(j)], s.dec[near].float(), s.fea[near], off, off.norm(dim=-1), s.given)
            from_ = eyes.expand(len(i), -1, -1) if not plainly else s.pos[i][:, None] - torch.nn.functional.normalize(torch.randn(len(i), 16, 3, device=D, generator=gen), dim=-1)
            true, y = s.dec[i, :48].float(), harmonics(s.pos[i], from_)
            seen = lambda c: (torch.einsum("nvk,nkc->nvc", y, c.view(-1, 16, 3)) + 0.5).clamp_min(0)                              # noqa: E731
            part = w[i] / w[i].sum(1).sqrt().clamp_min(1e-12)[:, None]
            a, b = ((((seen(c) - seen(true)).pow(2)).sum(2) * part).sum() for c in (new, hurt[j]))
            return a + 0.01 * ((new - true).pow(2).sum(1) * part.sum(1)).sum(), b

        for k in range(steps):
            for g in opt.param_groups:
                g["lr"] = lr * min(1, (k + 1) / 20) * (1 - k / steps)
            j = torch.searchsorted(chance, torch.rand(2048, device=D, dtype=torch.float64, generator=gen) * chance[-1]).clamp_max(len(feq) - 1)
            a, b = loss_of(net, j)
            opt.zero_grad(set_to_none=True)
            (a / b).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            curve.append((a / b).item())
        t1 = time.time()
        test = [v for v in fr.views(views[0].path.parents[1], "test")]
        test = test[:: max(1, -(-len(test) // 16))]
        dec = s.dec[:, :48].float()
        first = s.all(shared).float()
        second = torch.where(s.fea[:, None], s.all(net.eval()).float(), first)
        e, p = np.zeros(3), np.zeros(3)
        with torch.no_grad():
            for v in test:
                photo, want = fr.image(v, D), torch.round(s.picture(v, s.own.float(), True) * 255) / 255
                for c, colours in enumerate((dec, dec + first, dec + second)):
                    q = torch.round(s.picture(v, colours) * 255) / 255
                    e[c] += (q - want).pow(2).mean().item() / len(test)
                    p[c] += fr.psnr(q, photo) / len(test)
        done.setdefault(s.name, {})[f"{Path(fit).parent.name}/{Path(fit).stem} {steps} x {lr:g}{' fresh' * fresh}{' plain' * plainly}"] = {
            "pairs": len(feq), "loss": [round(float(np.mean(curve[:20])), 3), round(float(np.mean(curve[-20:])), 3)], "error": [round(100 * (x / e[0] - 1), 2) for x in e], "psnr": [round(x - p[0], 4) for x in p]}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(done, indent=1))
        print(f"{s.name} {len(s.pos)} ({len(feq)} pairs): on the pairs the error left goes from {np.mean(curve[:20]):.3f} to {np.mean(curve[-20:]):.3f} of the damaged one; pictures' error against the decoded: "
              f"shared {100 * (e[1] / e[0] - 1):+.1f} %, taught on inside {100 * (e[2] / e[0] - 1):+.1f} %; PSNR {p[1] - p[0]:+.4f}, {p[2] - p[0]:+.4f} dB; learning {t1 - t0:.0f} s, in all {time.time() - t0:.0f} s", flush=True)
        del s, w, hurt, dec, first, second, net, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
