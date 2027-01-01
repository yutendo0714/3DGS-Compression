"""What a short solution of the sent layer still lacks: its difference from a long one, along the axes of the pictures' own curvature. The curvature of a box and path is taken as ties x asked (what
gsclab.fcgs_sent_layer measures by noise on the last round: between the features, and by the columns); an axis's excess is curvature x difference^2 / 2, in units of the coding's error. Printed: the excess by
the axes' rank, by columns, by path, by how many views see the box; the same quadratic form for the short solution as a whole; what the pictures themselves say. Exploratory, dev only.

    e103_where_left.py <checkpoint> <kind> <scene, by size> <rate> <rows a box> <walks: "steps=1200;steps=2400;..."> <the long one, e.g. "steps=9600">"""
import json, os, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e103_newton as N
from e103_sent import of_kind
from gsclab import fcgs_bridge as fb, fcgs_layer_step, fcgs_restorer as RS, fcgs_sent_layer as SL
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_rate_quality import views_of
from gsclab.fcgs_train import scene_id, splits

COLUMNS = {"DC": range(0, 3), "degree 1": range(3, 12), "degree 2": range(12, 27), "degree 3": range(27, 48), "opacity": [48], "sizes": range(49, 52), "rotation": range(52, 56)}


def main():
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    fcgs_layer_step.AT_ONCE = int(os.environ.get("ROWS_AT_ONCE", fcgs_layer_step.AT_ONCE))
    SL.KEPT = int(float(os.environ.get("KEPT_GIB", SL.KEPT / 2 ** 30)) * 2 ** 30)
    fb.fcgs()
    checkpoint, kind, n, lam, a_box, short, long = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6].split(";"), sys.argv[7]
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    ply, rate = sorted(splits()["dev"], key=lambda p: p.stat().st_size)[n], state["rates"].index(lam)
    net, views, vs = of_kind(state, kind), RS.training_views(ply), views_of(ply)
    vs = vs[:: max(1, -(-len(vs) // 12))]
    s = RS.Decoded(fb.codec(lam), program("cuda"), rate, *fb.read_gaussians_cpu(ply), net.sets)
    base = RS.decoder_error(s, RS.spread(views, 8)) + RS.FLOOR
    _, (end, _), x, _ = SL.features(s, net, most=30000)
    net.axes[rate] = torch.stack([SL.axes_of(SL.moment(h)) for h in (x[:end], x[end:])])
    del x
    layer, s.near = SL.Layer(s, net, SL.many_for(len(s.pos), 1, a_box, 256)), None
    walk, fresh = N.adam_of(), dict(N.HOW)

    def solved(words: str) -> torch.Tensor:
        said = dict(w.split("=") for w in words.split(",") if w)
        N.HOW.update(fresh | {k: float(v) for k, v in said.items() if k in N.HOW})
        t = time.time()
        z = walk(layer, views, int(said["steps"]), float(said.get("lr", 0.001)), base)
        torch.cuda.synchronize()
        print(f"solved {words}: {time.time() - t:.0f} s", flush=True)
        return z

    def pictures(z: torch.Tensor) -> dict:
        def made():
            d = layer.corrections(z)
            return s.dec.float() + d[:, :48], s.geo + d[:, 48:]
        out = {}
        for name, some in (("test", vs), ("training", RS.spread(views, 24))):
            got = RS.judged(s, {"": lambda: s.dec.float(), "z": made}, some)
            out[name] = {"left": round(100 * RS.left(got["z"]["errors"], got[""]["errors"]), 2), "of the sum": round(100 * float(torch.as_tensor(got["z"]["errors"]).mean() / torch.as_tensor(got[""]["errors"]).mean()), 2)}
        return out

    best = solved(long)
    asked, ties, many = layer.asked[1:].clone(), layer.ties.clone(), layer.many
    whole = lambda z: (z[:1] + z[1:]) if many > 1 else z                                    # noqa: E731
    scale = 2 / (3 * views[0].width * views[0].height * base)
    power = ties.diagonal(dim1=2, dim2=3).sum(-1)                                            # [boxes, 2]
    values, axes = [], []
    for b in range(many):
        e, q = torch.linalg.eigh((ties[b] / power[b].clamp_min(1e-30)[:, None, None]).double())
        values.append(e.flip(-1).float().clamp_min(0))
        axes.append(q.flip(-1).float())
    values, axes = torch.stack(values), torch.stack(axes)                                    # [boxes, 2, F], [boxes, 2, F, F]
    curve = 4 / scale / len(views) * values[..., None] * asked[:, :, None]                   # [boxes, 2, F, 56]
    seen = {"the long one": pictures(best)}
    print(json.dumps({"scene": scene_id(ply)[:12], "boxes": many, "F": ties.shape[2], "views": len(views), "long": long, "pictures": seen["the long one"]}), flush=True)
    cuts = [0, 3, 10, 30, 60, 100, 150, 200, 300, 400, ties.shape[2]]
    for words in short:
        z = solved(words)
        off = axes.transpose(2, 3) @ (whole(z) - whole(best))
        excess, size, own = 0.5 * curve * off.pow(2), axes.transpose(2, 3) @ whole(best), 0.5 * curve * (axes.transpose(2, 3) @ whole(best)).pow(2)
        total = float(excess.sum())
        print(json.dumps({"short": words, "pictures": pictures(z), "excess by the quadratic form, % of the coding's error": round(100 * total, 2), "the long solution's own form": round(100 * float(own.sum()), 1)}), flush=True)
        by = lambda t: [round(100 * float(t[:, :, a: b].sum()) / float(t.sum()), 1) for a, b in zip(cuts, cuts[1:])]                    # noqa: E731
        print("   axes by rank", cuts, "\n     excess %   ", by(excess), "\n     curvature %", by(curve), "\n     own form % ", by(own), flush=True)
        print("     rms of the difference", [round(float(off[:, :, a: b].pow(2).mean().sqrt()), 4) for a, b in zip(cuts, cuts[1:])], "\n     rms of the long one   ", [round(float(size[:, :, a: b].pow(2).mean().sqrt()), 4) for a, b in zip(cuts, cuts[1:])], flush=True)
        for p, name in enumerate(("fea", "feq")):
            print("    ", name, f"{100 * float(excess[:, p].sum()) / total:.1f} %:", {k: round(100 * float(excess[:, p][:, :, list(c)].sum()) / total, 1) for k, c in COLUMNS.items()}, flush=True)
        order = excess.sum((1, 2, 3)).sort(descending=True)
        print("     boxes by their excess, %:", [round(100 * float(a) / total, 1) for a in order[0]][:16], flush=True)


if __name__ == "__main__":
    main()
