"""The sent layer's solution of the package on the path beside another form of it (Layer.solve of another copy of the module), taking turns: the pictures' error over the test views, PSNR's gain, the bytes, the seconds. Exploratory,
dev only. e103_lit_solve.py <the other fcgs_sent_layer.py> <checkpoint> <rate> <dev's scenes, by size> <kind> [turns]"""
import importlib.util, json, math, os, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e103_sent import of_kind
from gsclab import fcgs_bridge as fb, fcgs_restorer as RS, fcgs_sent_layer as SL
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_rate_quality import views_of
from gsclab.fcgs_train import scene_id, splits

spec = importlib.util.spec_from_file_location("gsclab.fcgs_sent_layer_other", sys.argv[1])
other = importlib.util.module_from_spec(spec)
spec.loader.exec_module(other)
if os.environ.get("GSCLAB_GPU_FRACTION"):
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
fb.fcgs()
lam, kind, turns = float(sys.argv[3]), sys.argv[5], int((sys.argv[6:] or [2])[0])
state, run, model = torch.load(sys.argv[2], map_location="cpu", weights_only=False), program("cuda"), fb.codec(lam)
rate, dev = state["rates"].index(lam), sorted(splits()["dev"], key=lambda p: p.stat().st_size)
for k in sys.argv[4].split(","):
    ply = dev[int(k)]
    net, views, vs = of_kind(state, kind), RS.training_views(ply), views_of(ply)
    vs = vs[:: max(1, -(-len(vs) // 12))]
    s = RS.Decoded(model, run, rate, *fb.read_gaussians_cpu(ply), net.sets)
    base = RS.decoder_error(s, RS.spread(views, 8)) + RS.FLOOR
    _, (end, _), x, _ = SL.features(s, net, most=30000)                 # (a network without axes: from some rows of the scene, so that the features need only 8 bits from the start)
    net.axes[rate] = torch.stack([SL.axes_of(SL.moment(h)) for h in (x[:end], x[end:])])
    del x
    torch.cuda.empty_cache()
    layer = SL.Layer(s, net, SL.many_for(len(s.pos), 1e5))
    s.near = None
    plain = RS.judged(s, {"": lambda: s.dec.float()}, vs)[""]
    print(json.dumps({"scene": scene_id(ply)[:12], "gaussians": len(s.pos), "rate": lam, "boxes": layer.many, "views": len(views), "psnr": round(plain["psnr"], 3)}), flush=True)
    for turn in range(turns):
        for name, solve in (("this package's", SL.Layer.solve), ("the other's", other.Layer.solve)):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t = time.time()
            z = solve(layer, views, 1200, 2e-3, base)
            torch.cuda.synchronize()
            took = time.time() - t
            codes = SL.written(z, 0.01, 0.02)

            def made():
                d = layer.corrections(SL.read(codes, z.shape[2]))
                return s.dec.float() + d[:, :48], s.geo + d[:, 48:]
            got = RS.judged(s, {"x": made}, vs)["x"]
            print(json.dumps({"solution": name, "turn": turn, "left, geometric mean": round(100 * (RS.left(got["errors"], plain["errors"]) - 1), 2), "psnr": round(got["psnr"] - plain["psnr"], 4), "kB": round(len(codes) / 1000, 1),
                              "seconds": round(took, 1), "peak GiB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}), flush=True)
    del s, layer, z
    torch.cuda.empty_cache()
