"""The sent layer's solution with other steps than Adam's plain ones (exploratory, dev only): Adam moves every number of a matrix at the same pace, also those of which the pictures hardly say anything, and these
then stand anywhere in views that the solution has not seen, and cost bytes. With `least` = c a number's slope is measured against c times the mean size of its matrix's slopes, too: what has small slopes
moves less.

    e103_adam.py <checkpoint> <rate> <dev's scenes, by size, or a name's beginning> <kinds> <forms> [key=value ...]        test=12

forms: how many boxes (0: gsclab.fcgs_sent_layer.many_for, 100,000 rows a box), with options behind a colon each: 4:least=0.3:steps=1200:lr=0.002:box=0.02 (box: the boxes' integers' step; the scene's own is 0.01). first=0.9, second=0.999: Adam's two means. warm=0.2: the
scene's matrix alone for the first fifth of the steps. pool=1: a number's slope is measured against the mean size of its column's slopes (over the features) instead of its own.

Prints per form the pictures' error (geometric mean over the test views, and the mean), PSNR's gain on the photographs, the bytes, seconds, the error on training views.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e103_layers import errors, photographed
from e103_sent import of_kind

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_render as fr
from gsclab import fcgs_restorer as RS
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_rate_quality import views_of
from gsclab.fcgs_sent_layer import KEPT, Layer, many_for, read, written
from gsclab.fcgs_train import scene_id, splits


def solve(layer: Layer, views: list, steps: int, lr: float, base: float, least: float, first: float = 0.9, second: float = 0.999, warm: float = 0.0, rise: float = 0.1, pool: float = 0.0) -> torch.Tensor:
    """Layer.solve with the floor under the slopes' sizes."""
    s, z = layer.s, layer.none()
    m, v, kept, room = torch.zeros_like(z), torch.zeros_like(z), {}, KEPT if steps > len(views) else 0
    order = torch.cat([torch.randperm(len(views), generator=torch.Generator().manual_seed(k)) for k in range(-(-steps // len(views)))]).tolist()[: steps]
    for k, j in enumerate(order):
        if j in kept:
            want, seen = kept[j][0].float() / 255, kept[j][1]
        else:
            want, seen = layer._shown(views[j])
            room -= want.numel() + 4 * len(seen[0])
            if room >= 0:
                kept[j] = (want * 255).round().to(torch.uint8), seen
        rows, now = layer.numbers(seen), layer.corrections(z, seen)
        shown = s.dec[rows].float().add_(now[:, :48]).requires_grad_(True), s.geo[rows].add_(now[:, 48:]).requires_grad_(True)
        error = (RS.draw(s.pos[rows], shown[1], views[j], shown[0]).clamp(0, 1) - want).pow(2).mean() / base
        by = torch.cat(torch.autograd.grad(error, shown), 1)
        del shown, error
        g = layer.slope(by, now, seen)
        del by
        if len(z) > 1 and k < warm * steps:
            g[1:] = 0
        m.lerp_(g, 1 - first)
        v.lerp_(g * g, 1 - second)
        along = min(1.0, (k + 1) / max(1.0, rise * steps)) * 0.5 * (1 + math.cos(math.pi * max(0.0, (k + 1 - rise * steps) / ((1 - rise) * steps))))
        size = (v.lerp(v.mean(2, keepdim=True), pool) / (1 - second ** (k + 1))).sqrt()
        z -= along * lr * (m / (1 - first ** (k + 1))) / (size + least * (v.mean((2, 3), keepdim=True) / (1 - second ** (k + 1))).sqrt() + 1e-12)
    return z


def main():
    path, lam, which, kinds, forms = sys.argv[1], float(sys.argv[2]), sys.argv[3].split(","), sys.argv[4].split(","), sys.argv[5].split(",")
    w = {"steps": "1200", "lr": "0.002", "least": "0", "test": "12", "box": "0.02", "first": "0.9", "second": "0.999", "warm": "0", "pool": "0", **dict(x.split("=") for x in sys.argv[6:])}
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    fb.fcgs()
    state, run = torch.load(path, map_location="cpu", weights_only=False), program("cuda")
    dev = sorted(splits()["dev"], key=lambda p: p.stat().st_size)
    plys = [dev[int(v)] if v.isdigit() and int(v) < len(dev) else next(p for p in dev if scene_id(p).startswith(v)) for v in which]
    for ply in plys:
        xyz, fea = fb.read_gaussians_cpu(ply)
        everyone, vs = RS.training_views(ply), views_of(ply)
        vs, looked = vs[:: max(1, -(-len(vs) // int(w["test"])))], RS.spread(everyone, 12)
        model, rate = fb.codec(lam), state["rates"].index(lam)
        for kind in kinds:
            torch.cuda.empty_cache()
            net = of_kind(state, kind)
            s = RS.Decoded(model, run, rate, xyz, fea, net.sets)
            base = RS.decoder_error(s, RS.spread(everyone, 8)) + RS.FLOOR
            plain, before = RS.judged(s, {"": lambda: s.dec.float()}, vs)[""], errors(s, s.dec.float(), s.geo, looked)
            photographs = [fr.image(v, "cpu") for v in vs]
            flat = photographed(s, s.dec.float(), s.geo, vs, photographs)
            print(json.dumps({"scene": scene_id(ply)[:12], "rate": lam, "kind": kind, "gaussians": len(xyz), "psnr": round(plain["psnr"], 3), "training views": len(everyone)}), flush=True)
            layers = {}
            for form in forms:
                many, *options = form.split(":")
                many = many if int(many) else str(many_for(len(xyz), 1e5))
                o = {**w, **dict(x.split("=") for x in options)}
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                if many not in layers:
                    layers.clear()
                    layers[many] = Layer(s, net, int(many))
                layer, t0 = layers[many], time.time()
                z = solve(layer, everyone, int(o["steps"]), float(o["lr"]), base, float(o["least"]), float(o["first"]), float(o["second"]), float(o["warm"]), pool=float(o["pool"]))
                torch.cuda.synchronize()
                took = round(time.time() - t0, 1)
                codes = written(z, 0.01, float(o["box"]))
                back = read(codes, z.shape[2])

                def made():
                    d = layer.corrections(back)
                    return s.dec.float() + d[:, :48], s.geo + d[:, 48:]
                got = RS.judged(s, {"x": made}, vs)["x"]
                c, g = made()
                after, now = errors(s, c, g, looked), photographed(s, c, g, vs, photographs)
                del c, g
                print(json.dumps({"form": form, "boxes": int(many), "geo": round(100 * (RS.left(got["errors"], plain["errors"]) - 1), 2), "error": round(100 * (got["error"] / plain["error"] - 1), 2), "psnr": round(got["psnr"] - plain["psnr"], 4),
                                  "kB": round(len(codes) / 1000, 1), "trained geo": round(100 * (RS.left(after, before) - 1), 2), "by view": [round(100 * b / a) for a, b in zip(plain["errors"], got["errors"])], "dB by view": [round(100 * float(v)) for v in 10 * torch.log10(flat[:, 2] / now[:, 2])],
                                  "size": [round(float(y.abs().mean()), 4) for y in (z[:1], z[1:]) if len(y)], "zeros": [round(float((y.abs() < u / 2).float().mean()), 3) for y, u in ((z[:1], 0.01), (z[1:], float(o["box"]))) if len(y)],
                                  "seconds": took, "peak": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}), flush=True)
                del z, back
            del s, net, layers


if __name__ == "__main__":
    main()
