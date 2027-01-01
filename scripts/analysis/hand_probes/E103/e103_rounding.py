"""How the sent table is best rounded: one step for all numbers, or steps by what the pictures ask of a column (of a feature), told by the slopes that the walk to the solution has seen (e103_paces.py keeps
both). Exploratory, dev only.    e103_rounding.py <checkpoint> <out.json> <a solution's file> ...

A number's rounding error costs its curvature times its square, and the squares of a slope's noise stand for the curvature: the bytes are spent best when step^2 x curvature is the same everywhere. `p`: the
steps go by the slopes' mean square to the power -p / 2 (0: all alike, 1: as the rule says), held within `most` times the common one; `col`: by the column (and matrix), `both`: by the feature too, the
    mean step the same in every matrix; `box`: from matrix to matrix; `box, col` and `box, col, feature`: all of it. FORMS (form:p/form:p/...) and AT (steps) choose among them."""
import json, math, os, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e103_sent import of_kind
from gsclab import fcgs_bridge as fb, fcgs_restorer as RS, fcgs_sent_layer as SL, table_coder
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_rate_quality import views_of
from gsclab.fcgs_train import scene_id, splits

if os.environ.get("GSCLAB_GPU_FRACTION"):
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
fb.fcgs()
state, run, dev = torch.load(sys.argv[1], map_location="cpu", weights_only=False), program("cuda"), {scene_id(p)[:12]: p for p in splits()["dev"]}
out = Path(sys.argv[2])
found = json.loads(out.read_text()) if out.exists() else {}


def relative(seen: dict, z: torch.Tensor, form: str, p: float, most: float) -> torch.Tensor:
    """Steps [cells, 2, F, 56] (or what spreads to it) around 1: their mean logarithm is 0 in every matrix."""
    if form == "one":
        return torch.ones(1, 1, 1, 1, device=z.device)
    square = seen["by number"].to(z.device).diagonal(dim1=2, dim2=3)[:, :, None]                        # [cells, 2, 1, 56]
    if form == "col of the path":
        square = square[1:].mean(0, keepdim=True) if len(square) > 1 else square
    way = -0.5 * p * square.clamp_min(square.amax() * 1e-12).log()
    whole = -0.5 * p * square.mean(-1, keepdim=True).clamp_min(square.amax() * 1e-12).log()             # [cells, 2, 1, 1]
    way = way - way.mean(-1, keepdim=True) if form != "box" else torch.zeros_like(whole)
    if form in ("both", "box, col, feature"):
        more = seen["by feature"].to(z.device).diagonal(dim1=2, dim2=3)[:, :, :, None]                  # [1, 2, F, 1]
        more = -0.5 * p * more.clamp_min(more.amax() * 1e-12).log()
        way = way + more - more.mean(2, keepdim=True)
    way = way.clamp(-math.log(most), math.log(most))
    if form.startswith("box"):                                                                          # (between the matrices, too: the boxes' own around 1, the scene's where the rule puts it)
        way = way + (whole - whole[1:].mean()).clamp(-math.log(16), math.log(16))
    return (way * 4 / math.log(2)).round().mul(math.log(2) / 4).exp()                                   # (quarters of an octave: a byte each)


for name in sys.argv[3:]:
    saved = torch.load(name, map_location="cpu", weights_only=True)
    if not saved["seen"]:
        continue
    sid, lam, ply = saved["scene"], saved["rate"], dev[saved["scene"]]
    model, rate, net = fb.codec(lam), state["rates"].index(lam), of_kind(state, saved["kind"])
    s = RS.Decoded(model, run, rate, *fb.read_gaussians_cpu(ply), net.sets)
    _, (end, _), x, _ = SL.features(s, net, most=30000)
    net.axes[rate] = torch.stack([SL.axes_of(SL.moment(h)) for h in (x[:end], x[end:])])
    del x
    torch.cuda.empty_cache()
    layer, z = SL.Layer(s, net, saved["many"]), saved["z"].cuda()
    s.near = None
    vs, near = views_of(ply), RS.spread(RS.training_views(ply), 24)
    vs = vs[:: max(1, -(-len(vs) // 12))]
    wants = [RS.fine_pictures(s.pos, s.own_geo, some, s.own.float()) for some in (vs, near)]
    plain = [RS.judged(s, {"": lambda: s.dec.float()}, some, want=w)[""] for some, w in zip((vs, near), wants)]

    def of(table: torch.Tensor) -> list:
        def made():
            d = layer.corrections(table)
            return s.dec.float() + d[:, :48], s.geo + d[:, 48:]
        got = [RS.judged(s, {"x": made}, some, want=w)["x"] for some, w in zip((vs, near), wants)]
        return [round(100 * (RS.left(g["errors"], b["errors"]) - 1), 2) for g, b in zip(got, plain)] + [round(got[0]["psnr"] - plain[0]["psnr"], 4)]

    print(json.dumps({"solution": Path(name).name, "gaussians": len(s.pos), "not rounded": of(z)}), flush=True)
    cells = torch.tensor([1.0] + [2.0] * (len(z) - 1), device=z.device)[:, None, None, None]              # (the boxes' steps are twice the scene's)
    forms = os.environ.get("FORMS", "one:0/col:0.5/col:1/col of the path:1/both:0.5/both:1")
    for form, p, most in ((f, float(q), 8) for f, q in (w.split(":") for w in forms.split("/"))):
        for step in map(float, os.environ.get("AT", "0.005,0.01,0.02").split(",")):
            key = f"{Path(name).name} {form} {p} {step}"
            if key in found:
                continue
            steps = step * (2.0 if form.startswith("box") else cells) * relative(saved["seen"], z, form, p, most)
            whole = (z / steps).round()
            codes = table_coder.write(whole.int().cpu().numpy(), SL.GROUP, SL.KIND)
            extra = {"one": 0, "col": 112 * len(z), "col of the path": 112, "both": 112 * len(z) + 2 * z.shape[2], "box": 2 * len(z), "box, col": 112 * len(z),
                     "box, col, feature": 112 * len(z) + 2 * z.shape[2]}[form]                                   # (the steps' own bytes)
            left, there, psnr = of(whole * steps)
            found[key] = {"left": left, "left in training views": there, "psnr": psnr, "kB": round((len(codes) + extra) / 1000, 1)}
            out.write_text(json.dumps(found, indent=1))
            print(json.dumps({"form": form, "p": p, "step": step} | found[key]), flush=True)
    del s, layer, z
    torch.cuda.empty_cache()
