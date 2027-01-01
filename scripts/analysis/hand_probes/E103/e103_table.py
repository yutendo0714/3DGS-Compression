"""The sent layer as the encoder makes it (Layer.solve, then Layer.sent, which rounds and chooses the steps by what the bytes are worth), with boxes of other sizes and from other networks: the pictures' error
on the test views, the bytes, and what both come to together, (the scene's file + the bytes) x (share of the error left)^0.3 against the file alone. Exploratory, dev only.

    e103_table.py <checkpoint> <out.json> <kind,...> <scenes, by size> <rates> <rows a box,...> [steps=2400] [lr=0.001] [at=0.02,0.028,0.04,0.056,0.08] [views=16]"""
import json, os, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e103_sent import of_kind
from gsclab import fcgs_bridge as fb, fcgs_layer_step, fcgs_restorer as RS, fcgs_sent_layer as SL
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_rate_quality import views_of
from gsclab.fcgs_train import scene_id, splits

A_GAUSSIAN = {0.0001: 13.5, 0.0004: 10.7, 0.0016: 8.4}                  # bytes of a file with the learnt head


def main():
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    fcgs_layer_step.AT_ONCE = int(os.environ.get("ROWS_AT_ONCE", fcgs_layer_step.AT_ONCE))        # (fewer: less of the card's memory, the features laid out twice a step)
    SL.KEPT = int(float(os.environ.get("KEPT_GIB", SL.KEPT / 2 ** 30)) * 2 ** 30)                      # (less: the views that find no room are drawn anew at every visit, which only costs time)
    fb.fcgs()
    checkpoint, out, kinds, scenes, rates, sizes = sys.argv[1], Path(sys.argv[2]), *(v.split(",") for v in sys.argv[3:7])
    how = {"steps": "2400", "lr": "0.001", "at": "0.02,0.028,0.04,0.056,0.08", "views": "16", **dict(w.split("=") for w in sys.argv[7:])}
    state, run, dev = torch.load(checkpoint, map_location="cpu", weights_only=False), program("cuda"), sorted(splits()["dev"], key=lambda p: p.stat().st_size)
    found = json.loads(out.read_text()) if out.exists() else {}
    for lam in map(float, rates):
        model, rate = fb.codec(lam), state["rates"].index(lam)
        for n in scenes:
            ply = dev[int(n)]
            sid, said = scene_id(ply)[:12], False
            for kind in kinds:
                names = {a: f"{sid} {lam} {kind} {float(a):.0f} " + ",".join(f"{k}={v}" for k, v in how.items()) for a in sizes}
                left = [a for a in sizes if names[a] not in found]
                if not left:
                    continue
                net, views, vs = of_kind(state, kind), RS.training_views(ply), views_of(ply)
                vs = vs[:: max(1, -(-len(vs) // 12))]
                s = RS.Decoded(model, run, rate, *fb.read_gaussians_cpu(ply), net.sets)
                base = RS.decoder_error(s, RS.spread(views, 8)) + RS.FLOOR
                _, (end, _), x, _ = SL.features(s, net, most=30000)
                net.axes[rate] = torch.stack([SL.axes_of(SL.moment(h)) if len(h) else torch.eye(h.shape[1], device=h.device) for h in (x[:end], x[end:])])      # (SPZ's rows have one path)
                del x
                plain = RS.judged(s, {"": lambda: s.dec.float()}, vs)[""]
                if not said:
                    lead = RS.judged(s, {"own": lambda: (s.own.float(), s.own_geo)}, vs)["own"]["psnr"] - plain["psnr"]
                    print(json.dumps({"scene": sid, "gaussians": len(s.pos), "rate": lam, "views": len(views), "psnr": round(plain["psnr"], 3), "the uncompressed scene's": round(lead, 4), "error of the pictures": float(f"{base:.4g}")}), flush=True)
                    said = True
                size, near = len(s.pos) * A_GAUSSIAN[lam], None if s.near is None else s.near.cpu()
                for a in left:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    s.near = None if near is None else near.cuda()
                    layer, s.near = SL.Layer(s, net, SL.many_for(len(s.pos), 1, float(a), 256)), None
                    torch.cuda.synchronize()
                    t = [time.time()]
                    z = layer.solve(views, int(how["steps"]), float(how["lr"]), base)
                    torch.cuda.synchronize()
                    t.append(time.time())
                    codes, tried = layer.sent(z, RS.spread(views, int(how["views"])), size, tuple(map(float, how["at"].split(","))))
                    kept = out.parent / "tables"                                     # (for looks at how the integers are coded)
                    kept.mkdir(exist_ok=True)
                    (kept / f"{sid}_{lam}_{kind}_{layer.many}.bin").write_bytes(codes)
                    torch.cuda.synchronize()
                    t.append(time.time())

                    def made(table):
                        d = layer.corrections(table)
                        return s.dec.float() + d[:, :48], s.geo + d[:, 48:]
                    got = RS.judged(s, {"sent": lambda: made(SL.read(codes, z.shape[2])), "whole": lambda: made(z)}, vs)                          # noqa: B023
                    share, whole = (RS.left(got[k]["errors"], plain["errors"]) for k in ("sent", "whole"))
                    row = {"boxes": layer.many, "left": round(100 * (share - 1), 2), "not rounded": round(100 * (whole - 1), 2), "psnr": round(got["sent"]["psnr"] - plain["psnr"], 4), "kB": round(len(codes) / 1000, 1),
                           "together": round(100 * ((1 + len(codes) / size) * share ** SL.POWER - 1), 2), "seconds": [round(b - a, 1) for a, b in zip(t, t[1:])], "peak GiB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                           "tried (step, % left in training views, kB, together)": [[v, round(100 * (e - 1), 2), round(b / 1000, 1), round(100 * ((1 + b / size) * e ** SL.POWER - 1), 2)] for v, e, b in tried]}
                    found = json.loads(out.read_text()) if out.exists() else {}
                    found[names[a]] = row
                    out.write_text(json.dumps(found, indent=1))
                    print(json.dumps({"kind": kind, "F": z.shape[2]} | row), flush=True)
                    del layer, z
                del s, near
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
