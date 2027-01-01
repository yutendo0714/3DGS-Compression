"""What FCGS's own rate buys on dev's scenes, for the exchange between bytes and error (gsclab.fcgs_sent_layer.POWER): per scene and rate, on test views, the squared error of the decoded scene's pictures
against the uncompressed one's (the geometric mean over the views, as gsclab.fcgs_restorer.left takes it), and the PSNR of both against the photographs. Exploratory, dev only.

    e103_exchange.py <out.json> <first scene, by size> <last + 1> [most views, 16]        (goes on from what is there; prints the exponents at the end)"""
import json, math, os, sys
from pathlib import Path
import torch
from gsclab import fcgs_bridge as fb, fcgs_restorer as RS
from gsclab.fcgs_rate_quality import views_of
from gsclab.fcgs_train import scene_id, splits

RATES = (0.0001, 0.0004, 0.0016)
BYTES = {"learning": (13.350, 10.687, 8.267), "F0": (18.144, 13.938, 10.396)}              # a Gaussian, the official test's real files (E094)


def slope(y: list, x: list) -> float:
    mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)


def exponents(found: dict) -> None:
    """size ~ error^-p over the three rates: p."""
    for name, size in BYTES.items():
        s = [math.log(v) for v in size]
        by = {k: [-slope(s, [math.log(r[str(lam)][k]) for lam in RATES]) for r in found.values() if all(r[str(lam)][k] > 0 for lam in RATES)] for k in ("error", "loss")}
        mean = {k: [math.log(sum(r[str(lam)][k] for r in found.values()) / len(found)) for lam in RATES] for k in ("error", "loss")}
        print(name, {k: f"scene by scene {sum(v) / len(v):.3f} (sd {(sum((a - sum(v) / len(v)) ** 2 for a in v) / max(1, len(v) - 1)) ** 0.5:.3f}, n {len(v)}), of the means {-slope(s, mean[k]):.3f}" for k, v in by.items()})


def main():
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    fb.fcgs()
    out, most = Path(sys.argv[1]), int(sys.argv[4]) if len(sys.argv) > 4 else 16
    found, dev = json.loads(out.read_text()) if out.exists() else {}, sorted(splits()["dev"], key=lambda p: p.stat().st_size)
    models = {lam: fb.codec(lam) for lam in RATES}
    for ply in dev[int(sys.argv[2]): int(sys.argv[3])]:
        sid = scene_id(ply)[:12]
        if sid in found:
            continue
        vs, rec, xyz = views_of(ply), {}, fb.read_gaussians_cpu(ply)
        vs, want = vs[:: max(1, -(-len(vs) // most))], None
        for lam in RATES:
            s = RS.Decoded(models[lam], None, 0, *xyz, 0)
            want = None                                                 # (another rate has the rows in another order: drawn anew)
            got = RS.judged(s, {"fcgs": lambda: s.dec.float(), "own": lambda: (s.own.float(), s.own_geo)}, vs, want=want)                    # noqa: B023
            e = got["fcgs"]["errors"]
            rec[str(lam)] = {"error": math.exp(sum(math.log(v + 1e-9) for v in e) / len(e)), "loss": got["own"]["psnr"] - got["fcgs"]["psnr"], "psnr": got["fcgs"]["psnr"], "gaussians": len(s.pos)}
            del s
            torch.cuda.empty_cache()
        found[sid] = rec
        out.write_text(json.dumps(found, indent=1))
        print(json.dumps({"scene": sid, "gaussians": rec["0.0001"]["gaussians"], **{str(lam): [float(f"{rec[str(lam)][k]:.4g}") for k in ("error", "loss")] for lam in RATES}}), flush=True)
    exponents(found)


if __name__ == "__main__":
    main()
