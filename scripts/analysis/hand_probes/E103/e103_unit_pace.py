"""How far one step of the sent layer's walk throws a picture, in units of the error that the walk is there to take away: if every number moved by `lr` with a random sign, the picture's squared error would grow by
lr^2 / 2 x the trace of its curvature, which the slopes for noise in the error's place give (gsclab.fcgs_sent_layer.Layer.solve measures them for the rounding). A pace that suits one rate or scene suits
another only if this share is alike; else it should go with one over its root. Printed: the share for lr = 0.001 at the beginning (nothing sent), a mean over some views, whole and by the two paths, and per box.
Exploratory, dev only.

    e103_unit_pace.py <checkpoint> <kind> <scenes, by size> <rates> <rows a box> [views, default 24]"""
import json, os, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e103_sent import of_kind
from gsclab import fcgs_bridge as fb, fcgs_layer_step as LS, fcgs_restorer as RS, fcgs_sent_layer as SL
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_train import scene_id, splits
from gsclab.fcgs_way_back import Eye


@torch.no_grad()
def main():
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    LS.AT_ONCE = int(os.environ.get("ROWS_AT_ONCE", LS.AT_ONCE))
    fb.fcgs()
    checkpoint, kind, a_box = sys.argv[1], sys.argv[2], float(sys.argv[5])
    many_views = int(sys.argv[6]) if len(sys.argv) > 6 else 24
    state, dev = torch.load(checkpoint, map_location="cpu", weights_only=False), sorted(splits()["dev"], key=lambda p: p.stat().st_size)
    for n in map(int, sys.argv[3].split(",")):
        for lam in map(float, sys.argv[4].split(",")):
            ply, rate = dev[n], state["rates"].index(lam)
            net, views = of_kind(state, kind), RS.training_views(ply)
            s = RS.Decoded(fb.codec(lam), program("cuda"), rate, *fb.read_gaussians_cpu(ply), net.sets)
            base = RS.decoder_error(s, RS.spread(views, 8))
            _, (end, _), x, _ = SL.features(s, net, most=30000)
            net.axes[rate] = torch.stack([SL.axes_of(SL.moment(h)) for h in (x[:end], x[end:])])
            del x
            layer, s.near = SL.Layer(s, net, SL.many_for(len(s.pos), 1, a_box, 256)), None
            z, gen, by_path, slopes = layer.none(), torch.Generator("cuda").manual_seed(0), torch.zeros(2, device="cuda"), []
            for view in RS.spread(views, many_views):
                want, seen = layer._shown(view)
                scale = 2 / (want.numel() * base)
                noise = torch.randint(0, 2, want.shape, generator=gen, device="cuda").float() - 0.5
                g, _, _, by = LS.slope(layer, z, Eye(view), want, seen, scale, None, noise)
                by, g = by[layer.many > 1:], g[layer.many > 1:]
                by_path += 2 * 0.001 ** 2 / scale * by.pow(2).sum((0, 2, 3))
                slopes.append(float(g.abs().sum() * 0.001))
            by_path /= many_views
            print(json.dumps({"scene": scene_id(ply)[:12], "rate": lam, "boxes": layer.many, "error of the pictures": float(f"{base:.3g}"), "a random step's share of it": float(f"{float(by_path.sum()):.3g}"),
                              "by the fea and feq paths": [float(f"{float(v):.3g}") for v in by_path], "what a step along the slopes' signs would take away at first": float(f"{sum(slopes) / len(slopes):.3g}")}), flush=True)
            del s, layer
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
