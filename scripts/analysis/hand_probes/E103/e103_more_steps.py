"""The sent layer's solution with more steps and with smaller boxes, now that a step costs a quarter or less (gsclab.fcgs_way_back): the pictures' error over the test views, PSNR's gain, bytes, seconds.
Exploratory, dev only. e103_more_steps.py <checkpoint> <out.json> <kind> <scenes, by size> <rates> <rows a box, ...> <steps, ...>      (a finished solution is not made again)"""
import json, math, os, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e103_sent import of_kind
from gsclab import fcgs_bridge as fb, fcgs_restorer as RS, fcgs_sent_layer as SL
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_rate_quality import views_of
from gsclab.fcgs_train import scene_id, splits

if os.environ.get("GSCLAB_GPU_FRACTION"):
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
fb.fcgs()
checkpoint, out, kind, scenes, rates, sizes, steps = sys.argv[1], Path(sys.argv[2]), sys.argv[3], *(sys.argv[k].split(",") for k in (4, 5, 6, 7))
state, run, dev = torch.load(checkpoint, map_location="cpu", weights_only=False), program("cuda"), sorted(splits()["dev"], key=lambda p: p.stat().st_size)
found = json.loads(out.read_text()) if out.exists() else {}
for lam in map(float, rates):
    model, rate = fb.codec(lam), state["rates"].index(lam)
    for k in scenes:
        ply = dev[int(k)]
        sid = scene_id(ply)[:12]
        name = lambda a_box, count: f"{sid} {lam} {kind} {float(a_box):.0f} {count}"                      # noqa: E731
        if all(name(a, c) in found for a in sizes for c in steps):
            continue
        net, views, vs = of_kind(state, kind), RS.training_views(ply), views_of(ply)
        vs = vs[:: max(1, -(-len(vs) // 12))]
        t = time.time()
        s = RS.Decoded(model, run, rate, *fb.read_gaussians_cpu(ply), net.sets)
        base = RS.decoder_error(s, RS.spread(views, 8)) + RS.FLOOR
        _, (end, _), x, _ = SL.features(s, net, most=30000)
        net.axes[rate] = torch.stack([SL.axes_of(SL.moment(h)) for h in (x[:end], x[end:])])
        del x
        torch.cuda.empty_cache()
        plain = RS.judged(s, {"": lambda: s.dec.float()}, vs)[""]
        print(json.dumps({"scene": sid, "gaussians": len(s.pos), "rate": lam, "views": len(views), "psnr": round(plain["psnr"], 3), "the uncompressed scene's": round(RS.judged(s, {"own": lambda: (s.own.float(), s.own_geo)}, vs)["own"]["psnr"] - plain["psnr"], 4),
                          "seconds": round(time.time() - t, 1)}), flush=True)
        done = {}
        for a_box in sizes:
            many = SL.many_for(len(s.pos), float(a_box))
            if many in done:                                            # (the same boxes under another name)
                continue
            done[many], layer = True, SL.Layer(s, net, many)
            for count in steps:
                if name(a_box, count) in found:
                    continue
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                t = time.time()
                z = layer.solve(views, int(count), 2e-3, base)
                torch.cuda.synchronize()
                took, peak, codes = time.time() - t, torch.cuda.max_memory_allocated() / 2 ** 30, SL.written(z, 0.01, 0.02)

                def made():
                    d = layer.corrections(SL.read(codes, z.shape[2]))
                    return s.dec.float() + d[:, :48], s.geo + d[:, 48:]
                got = RS.judged(s, {"x": made}, vs)["x"]
                seen = RS.judged(s, {"x": made, "": lambda: s.dec.float()}, RS.spread(views, 12))         # (the same on training views: what more steps win there alone is not worth anything)
                row = {"gaussians": len(s.pos), "boxes": many, "left": round(100 * (RS.left(got["errors"], plain["errors"]) - 1), 2), "left in training views": round(100 * (RS.left(seen["x"]["errors"], seen[""]["errors"]) - 1), 2),
                       "psnr": round(got["psnr"] - plain["psnr"], 4), "kB": round(len(codes) / 1000, 1), "seconds": round(took, 1), "peak GiB": round(peak, 2),
                       "a view": [round(100 * (a / b - 1), 1) for a, b in zip(got["errors"], plain["errors"])]}
                found[name(a_box, count)] = row
                out.write_text(json.dumps(found, indent=1))
                print(json.dumps({"solution": name(a_box, count)} | {k: v for k, v in row.items() if k != "a view"}), flush=True)
                del z
            del layer
        del s
        torch.cuda.empty_cache()
