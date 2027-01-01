"""Other ways to walk to the sent layer's solution (Layer.solve: Adam, a view a step, a rise of a tenth and a cosine to 0): the pace, the moments, a mean over the last steps. What costs least time for the
pictures' error over the test views. Exploratory, dev only.

    e103_paces.py <checkpoint> <out.json> <kind> <scenes, by size> <rates> <rows a box> <way> ...      a way: steps=2400,lr=0.002[,b1=0.9][,b2=0.999][,rise=0.1][,low=0][,mean=0][,views=1][,turned=0][,squares=0]
                                                                                                       low: the share of the pace that the cosine ends at; mean: the last share of the steps over which Z is averaged;
                                                                                                       views: how many a step; turned: `Turned`'s kind; squares=1: with new turns the mean squares are guessed anew"""
import json, math, os, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e103_sent import of_kind
from gsclab import fcgs_bridge as fb, fcgs_layer_step, fcgs_restorer as RS, fcgs_sent_layer as SL
from gsclab.fcgs_layer_step import slope
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_rate_quality import views_of
from gsclab.fcgs_train import scene_id, splits
from gsclab.fcgs_way_back import Eye


class Turned:
    """Coordinates for the pace of each number: Adam works along the axes in which the slopes [boxes, 2, F, 56] of the steps so far do not go together, over the columns (one turn a matrix) and over the
    features, as SOAP does (arXiv 2409.11321). kind 1: the columns alone; 2: one turn of the features a path; 3: one a matrix. The turns are measured again at steps 32, 64, 128 ..."""

    def __init__(self, z, kind: int, until: int):
        boxes, F, d = z.shape[0], z.shape[2], z.device
        self.F = F
        self.kind, self.until, self.taken, self.over, self.right = kind, until, 0, torch.zeros(boxes, 2, 56, 56, device=d), torch.eye(56, device=d).expand(boxes, 2, -1, -1)
        self.along = torch.zeros(boxes if kind == 3 else 1, 2, F, F, device=d) if kind > 1 else None
        self.left = torch.eye(F, device=d).expand_as(self.along) if kind > 1 else None

    def there(self, x):
        x = x @ self.right
        return self.left.transpose(2, 3) @ x if self.kind > 1 else x

    def back(self, x):
        x = self.left @ x if self.kind > 1 else x
        return x @ self.right.transpose(2, 3)

    def seen(self, g, k: int) -> bool:
        """Takes a step's slope; whether it is time to measure the turns again."""
        self.over += g.transpose(2, 3) @ g
        if self.kind > 1:
            by = g @ g.transpose(2, 3)
            self.along += by if self.kind == 3 else by.sum(0, keepdim=True)
        self.taken += 1
        return k + 1 >= 32 and not k + 1 & k and k + 1 <= self.until

    def renew(self) -> torch.Tensor:
        """New turns; what the slopes' mean squares along them are, were the two sides independent (like z)."""
        def turns(a):
            whole = a.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-30)
            size, axes = torch.linalg.eigh((a / whole[..., None, None]).double())
            return size.clamp_min(0).float(), axes.float(), whole
        right, self.right, whole = turns(self.over)
        squares = right[:, :, None] * (whole / self.taken)[..., None, None]
        if self.kind == 1:
            return squares.expand(-1, -1, self.F, -1) / self.F
        left, self.left, _ = turns(self.along)
        return left[..., None] * squares


STEPS = [tuple(map(float, w.split("/"))) for w in os.environ.get("TABLE_STEPS", "").split(",") if w]              # other steps of the written table, <the scene's>/<the boxes'>


def solve(layer, views: list, base: float, steps: int, lr: float, b1: float = 0.9, b2: float = 0.999, rise: float = 0.1, low: float = 0.0, mean: float = 0.0, many: int = 1, turned: float = 0, squares: float = 0) -> torch.Tensor:
    z, eyes, kept, room = layer.none(), {}, {}, SL.KEPT
    axes = Turned(z, int(turned), steps // 2) if turned else None
    m, v, total, taken, crowded = torch.zeros_like(z), torch.zeros_like(z), torch.zeros_like(z) if mean else None, 0, torch.zeros(1, dtype=torch.bool, device=z.device)
    order = torch.cat([torch.randperm(len(views), generator=torch.Generator().manual_seed(k)) for k in range(-(-steps * many // len(views)))]).tolist()
    for k in range(steps):
        g = 0
        for j in order[k * many: (k + 1) * many]:
            if j not in eyes:
                eyes[j] = Eye(views[j], z.device)
            want, seen = (kept[j][0].float() / 255, kept[j][1]) if j in kept else layer._shown(views[j])
            one, lit, more = slope(layer, z, eyes[j], want, seen, 2 / (want.numel() * base))
            g, crowded = g + one / many, crowded | more
            if j not in kept and room > 0:
                seen = layer._named(seen[0][lit])
                room -= want.numel() + 4 * len(seen[0])
                if room >= 0:
                    kept[j] = (want * 255).round().to(torch.uint8), seen
        if axes and axes.seen(g, k):                                    # (the slopes' mean goes along; their squares are taken as they stand, as if the axes had moved little)
            m = axes.back(m)
            guessed = axes.renew()
            m = axes.there(m)
            if squares:
                v = guessed * (1 - b2 ** k)                             # (the correction for the start is made below)
        g = axes.there(g) if axes else g
        m.lerp_(g, 1 - b1)
        v.lerp_(g * g, 1 - b2)
        along = min(1.0, (k + 1) / max(1.0, rise * steps)) * (low + (1 - low) * 0.5 * (1 + math.cos(math.pi * max(0.0, (k + 1 - rise * steps) / ((1 - rise) * steps)))))
        move = (m / (1 - b1 ** (k + 1))) / ((v / (1 - b2 ** (k + 1))).sqrt() + 1e-12)
        z -= along * lr * (axes.back(move) if axes else move)
        if mean and k >= (1 - mean) * steps:
            total, taken = total.add_(z), taken + 1
    assert not crowded
    solve.seen = {} if axes is None else {"by number": (axes.over / axes.taken).cpu(), "by feature": None if axes.along is None else (axes.along / axes.taken).cpu(), "steps": axes.taken}
    return total / taken if mean else z


def main():
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    fcgs_layer_step.AT_ONCE = int(os.environ.get("ROWS_AT_ONCE", fcgs_layer_step.AT_ONCE))        # (fewer: less of the card's memory, the features laid out twice a step)
    SL.KEPT = int(float(os.environ.get("KEPT_GIB", SL.KEPT / 2 ** 30)) * 2 ** 30)                      # (less: the views that find no room are drawn anew at every visit, which only costs time)
    fb.fcgs()
    assert all(v in SL.STEPS for w in STEPS for v in w), STEPS
    checkpoint, out, kind, scenes, rates, a_box, ways = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4].split(","), sys.argv[5].split(","), float(sys.argv[6]), sys.argv[7:]
    state, run, dev = torch.load(checkpoint, map_location="cpu", weights_only=False), program("cuda"), sorted(splits()["dev"], key=lambda p: p.stat().st_size)
    found = json.loads(out.read_text()) if out.exists() else {}
    for lam in map(float, rates):
        model, rate = fb.codec(lam), state["rates"].index(lam)
        for k in scenes:
            ply = dev[int(k)]
            sid = scene_id(ply)[:12]
            left = [w for w in ways if f"{sid} {lam} {kind} {a_box:.0f} {w}" not in found]
            if not left:
                continue
            net, views, vs = of_kind(state, kind), RS.training_views(ply), views_of(ply)
            vs = vs[:: max(1, -(-len(vs) // 12))]
            s = RS.Decoded(model, run, rate, *fb.read_gaussians_cpu(ply), net.sets)
            base = RS.decoder_error(s, RS.spread(views, 8)) + RS.FLOOR
            _, (end, _), x, _ = SL.features(s, net, most=30000)
            net.axes[rate] = torch.stack([SL.axes_of(SL.moment(h)) for h in (x[:end], x[end:])])
            del x
            torch.cuda.empty_cache()
            layer = SL.Layer(s, net, SL.many_for(len(s.pos), 1, a_box, 128))
            s.near = None
            near = RS.spread(views, 12)
            plain, there = (RS.judged(s, {"": lambda: s.dec.float()}, some)[""] for some in (vs, near))
            print(json.dumps({"scene": sid, "gaussians": len(s.pos), "rate": lam, "boxes": layer.many, "views": len(views), "psnr": round(plain["psnr"], 3),
                              "the uncompressed scene's": round(RS.judged(s, {"own": lambda: (s.own.float(), s.own_geo)}, vs)["own"]["psnr"] - plain["psnr"], 4)}), flush=True)
            for way in left:
                asked = {a: float(b) for a, b in (w.split("=") for w in way.split(","))}
                torch.cuda.synchronize()
                t = time.time()
                z = solve(layer, views, base, int(asked.pop("steps")), many=int(asked.pop("views", 1)), **asked)
                torch.cuda.synchronize()
                took, codes = time.time() - t, SL.written(z, 0.01, 0.02)
                keep = Path(os.environ.get("SAVE", "outputs/E103/_look/walks"))                            # (for a look at the rounding: e103_rounding.py)
                keep.mkdir(parents=True, exist_ok=True)
                torch.save({"z": z.cpu(), "seen": solve.seen, "many": layer.many, "scene": sid, "rate": lam, "kind": kind, "a_box": a_box, "way": way}, keep / f"{sid}_{lam}_{a_box:.0f}_{way}.pt")

                def made(codes=codes):
                    d = layer.corrections(SL.read(codes, z.shape[2]))
                    return s.dec.float() + d[:, :48], s.geo + d[:, 48:]
                got, seen = (RS.judged(s, {"x": made}, some)["x"] for some in (vs, near))
                others = {}
                for one, box in STEPS:
                    c = SL.written(z, one, box)
                    r = RS.judged(s, {"x": lambda: made(c)}, near)["x"]                                   # noqa: B023
                    others[f"{one}/{box}"] = [round(100 * (RS.left(r["errors"], there["errors"]) - 1), 2), round(len(c) / 1000, 1)]
                row = {"boxes": layer.many, "left": round(100 * (RS.left(got["errors"], plain["errors"]) - 1), 2), "left in training views": round(100 * (RS.left(seen["errors"], there["errors"]) - 1), 2),
                       "psnr": round(got["psnr"] - plain["psnr"], 4), "kB": round(len(codes) / 1000, 1), "seconds": round(took, 1), "size of Z": round(z.abs().mean().item(), 5), "peak GiB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                       "other steps (training views, kB)": others,
                       "a view": [round(100 * (a / b - 1), 1) for a, b in zip(got["errors"], plain["errors"])]}
                found[f"{sid} {lam} {kind} {a_box:.0f} {way}"] = row
                out.write_text(json.dumps(found, indent=1))
                print(json.dumps({"way": way} | {a: b for a, b in row.items() if a != "a view"}), flush=True)
                del z
            del s, layer
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
