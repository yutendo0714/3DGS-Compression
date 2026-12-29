"""The restoring network of e103_fit_sets.py taught on by pictures (E103, a look before its note). Taught row by row it takes two thirds of the rows' error away and a tenth of the pictures': in a pixel
many Gaussians share, errors that have nothing to do with each other average out, and what is left is what neighbours have in common; the rows' own errors say nothing about that. Here the loss is that
of the training views' pictures against the uncompressed scene's.

A picture depends on some hundred thousand rows, more than the network's graph has room for. So: the corrections of all rows that the view shows (those that hold 99.9 % of its light) are made without a
graph; the picture is rendered from them; its slope by the colours is taken; some thousand rows are drawn by the size of their slope, and the network is moved along (slope x output) over them: the
slope of the picture's loss by the network's numbers, on average. (With corrections kept from earlier steps it ran away: a step moves all rows together, and the kept ones do not show it.)

    e103_fit_pictures.py <folder of e103_scenes.py's train, dev> <out.json> <start: a fit's .pt> <steps> [<rate of learning> [<seed> [<training scenes at most> [<sets>]]]]        needs 3 to 4 GB

With `sets` ("own", 0, 012, ...) the network begins untaught (its corrections are 0), with the start's units only. Environment: ROWS (of a step), HELD (scenes on the card at a time), VISIT (steps after
which a new one comes), LIMIT (million Gaussians of a training scene at most).
"""
import copy
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from e103_fit_sets import D, Restorer  # noqa: E402

from gsclab import dl3dv_imgs as di  # noqa: E402
from gsclab import fcgs_render as fr  # noqa: E402
from gsclab.fcgs_train import scene_id  # noqa: E402

HELD, VISIT, ROWS, LIMIT, FLOOR = *(int(os.environ.get(k, v)) for k, v in (("HELD", 3), ("VISIT", 32), ("ROWS", 4096))), float(os.environ.get("LIMIT", 0.75)), 1e-4


class Scene:
    """A scene of e103_scenes.py on the card."""

    def __init__(self, file: Path, split: str, sets: str | None = None):
        r = self.r = torch.load(file, map_location="cpu", weights_only=True, mmap=False)
        if sets == "own":
            r["near"], r["sets"] = None, ""
        elif sets is not None and len(sets) < len(r["sets"]):           # (the other sets are not read: no room for them)
            K = r["near"].shape[1] // len(r["sets"])
            r["near"], r["sets"] = torch.cat([r["near"][:, r["sets"].index(c) * K: (r["sets"].index(c) + 1) * K] for c in sets], 1).clone(), sets
        ply = Path(self.r["ply"])
        self.name = scene_id(ply)[:12]
        self.views = fr.views(di.scene_dir(ply.parents[3].name, scene_id(ply)), split)

    def up(self):
        r = self.r
        self.pos, self.fea = r["pos"].to(D), r["fea"].to(D)
        self.near = r["near"].to(D) if r["sets"] else None
        self.geo, self.own_geo, self.own = r["geo"].to(D), r["own_geo"].to(D), r["own"].to(D)
        self.dec = torch.cat([r["dec"].to(D), self.geo.half()], 1)
        self.given = r["sets"]
        self.r = None
        return self

    def corrected(self, net, i):
        """The network's corrections [n, 48] for the rows i."""
        if not net.sets:
            return net(self.dec[i].float(), self.fea[i])
        near, given = self.near[i].long(), self.given
        if net.masked and len(net.sets) < len(given):
            K = near.shape[1] // len(given)
            near, given = torch.cat([near[:, given.index(str(k)) * K: (given.index(str(k)) + 1) * K] for k in net.sets], 1), "".join(str(k) for k in net.sets)
        off = self.pos[near] - self.pos[i][:, None]
        return net(self.dec[i].float(), self.fea[i], self.dec[near].float(), self.fea[near], off, off.norm(dim=-1), given)

    @torch.no_grad()
    def all(self, net):
        out = torch.empty(len(self.pos), 48, dtype=torch.half, device=D)
        for i in torch.arange(len(self.pos), device=D).split(131072 // (32 * max(1, len(net.sets)))):
            out[i] = self.corrected(net, i).half()
        return out

    def shown(self, view, share: float = 0.999):
        """The rows that hold this share of the picture's light (what a pixel gives to each Gaussian, summed over the pixels)."""
        with torch.enable_grad():
            flat = torch.full((len(self.pos), 48), 0.0, device=D, requires_grad=True)
            light = torch.autograd.grad(fr.render(self.pos, self.geo, view, flat).sum(), flat)[0][:, 0]
        size, rows = light.sort(descending=True)
        most = size.double().cumsum(0)
        return rows[: int(torch.searchsorted(most, share * most[-1])) + 1]

    def picture(self, view, colours, own: bool = False):
        return fr.render(self.pos, self.own_geo if own else self.geo, view, colours).clamp(0, 1)


@torch.no_grad()
def judged(net, files: list[Path], sets: str | None = None, most: int = 12) -> dict:
    """{scene: [the pictures' squared error against the uncompressed scene, in % of the decoder's own; PSNR against the photographs, minus the decoder's own]}, over test views."""
    out = {}
    for file in files:
        s = Scene(file, "test", sets).up()
        views = s.views[:: max(1, -(-len(s.views) // most))]
        dec = s.dec[:, :48].float()
        new = dec + s.all(net).float()
        e, p = np.zeros(2), np.zeros(2)
        for v in views:
            photo, want = fr.image(v, D), torch.round(s.picture(v, s.own.float(), True) * 255) / 255
            for j, c in enumerate((dec, new)):
                got = torch.round(s.picture(v, c) * 255) / 255
                e[j] += (got - want).pow(2).mean().item() / len(views)
                p[j] += fr.psnr(got, photo) / len(views)
        out[s.name] = [round(100 * (e[1] / e[0] - 1), 2), round(p[1] - p[0], 4)]
        del s, dec, new
        torch.cuda.empty_cache()
    return out


def main():
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    folder, out, start, steps = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    lr, seed, most = float(sys.argv[5]) if len(sys.argv) > 5 else 3e-4, *(int(sys.argv[i]) if len(sys.argv) > i else v for i, v in ((6, 0), (7, 10 ** 6)))
    fresh = sys.argv[8] if len(sys.argv) > 8 else None
    torch.manual_seed(seed)
    rng = np.random.default_rng([103, seed])
    got = torch.load(start, map_location="cpu", weights_only=True)
    s = got["net"]
    if fresh:
        got |= {"sets": fresh, "masked": True}
    net = Restorer(s["mean"], s["std"], s["error"], got["step"], got["sets"], got["width"], masked=got.get("masked", False))
    if not fresh:
        net.load_state_dict(s)
    sets = got["sets"] if got.get("masked", False) else None
    net, mean = net.to(D), copy.deepcopy(net).to(D).eval()               # (`mean`: a running average of the weights; it is what is judged and kept)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    train, dev = (sorted(folder.glob(f"{k}/*.pt")) for k in ("train", "dev"))
    train = [f for f in train if f.stat().st_size < LIMIT * 1e6 * 700][: most]
    curve = [{"step": 0, "seconds": 0, "dev": judged(mean, dev, sets)}] if not fresh else [{"step": 0, "seconds": 0, "dev": {}}]
    print(f"{len(train)} training scenes, {len(dev)} of dev; at the start {json.dumps(curve[0]['dev'])}", flush=True)
    order = [f for _ in range(steps // VISIT + HELD + 2) for f in (train[k] for k in rng.permutation(len(train)))][: steps // VISIT + HELD + 2]
    reader = ThreadPoolExecutor(1)
    coming = [reader.submit(Scene, f, "train", sets) for f in order[: HELD + 1]]
    told, held, t0 = HELD + 1, [], time.time()
    loss_of, seen = [], []
    for k in range(1, steps + 1):
        if (k - 1) % VISIT == 0 or len(held) < HELD:                     # (a new scene in the place of the oldest)
            if len(held) == HELD:
                held.pop(0)
                a = now = dec = want = colours = slope = None            # (nothing may hold the old scene's room)
                torch.cuda.empty_cache()
            new = coming.pop(0).result().up()
            if told < len(order):
                coming.append(reader.submit(Scene, order[told], "train", sets))
                told += 1
            held.append(new)
        a = held[int(rng.integers(len(held)))]
        v = a.views[int(rng.integers(len(a.views)))]
        with torch.no_grad():
            want, dec = a.picture(v, a.own.float(), True), a.dec[:, :48].float()
            base = (a.picture(v, dec) - want).pow(2).mean()
            now = dec.clone()
            rows = a.shown(v)
            with torch.autocast("cuda", torch.float16):                  # (it only says where the picture stands: twice as fast)
                for i in rows.split(131072 // (32 * max(1, len(net.sets)))):
                    now[i] += a.corrected(net, i).float()
            seen.append(len(rows) / len(dec))
        colours = now.requires_grad_(True)
        loss = (a.picture(v, colours) - want).pow(2).mean() / (base + FLOOR)
        slope = torch.autograd.grad(loss, colours)[0]
        with torch.no_grad():
            size = (slope * net.error[(~a.fea).long()]).norm(dim=1).double().cumsum(0)
            if size[-1] == 0:
                plan.step()
                continue
            i = torch.searchsorted(size, torch.rand(ROWS, device=D, dtype=torch.float64) * size[-1]).clamp_max(len(size) - 1)
            chance = torch.diff(size, prepend=size[:1] * 0)[i] / size[-1]
        got_ = a.corrected(net, i)
        opt.zero_grad(set_to_none=True)
        ((slope[i] * got_).sum(1) / chance.float()).mean().backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        plan.step()
        with torch.no_grad():
            f = min(0.998, (1 + k) / (10 + k))
            for p, q in zip(mean.parameters(), net.parameters()):
                p.lerp_(q, 1 - f)
        loss_of.append([(loss * (base + FLOOR) / base).item()])
        if k % max(1, steps // 6) == 0:
            curve.append({"step": k, "seconds": round(time.time() - t0), "train": round(100 * (np.mean(loss_of[-(steps // 6):]) - 1), 2), "rows a step": round(float(np.mean(seen)), 3), "dev": judged(mean, dev, sets)})
            print(json.dumps(curve[-1]), flush=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"start": start, "steps": steps, "lr": lr, "seed": seed, "scenes": len(train), "sets": got["sets"], "curve": curve}, indent=1))
            torch.save({**{k: v for k, v in got.items() if k != "net"}, "net": mean.state_dict()}, out.with_suffix(".pt"))
    reader.shutdown(wait=False, cancel_futures=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
