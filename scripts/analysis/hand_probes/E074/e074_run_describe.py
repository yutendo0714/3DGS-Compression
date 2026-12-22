"""Descriptive numbers for one E074 phase-2 training run on dev (not a verdict: H74-D is judged on the held-out scenes):
its geo bits per Gaussian, and its geo bits against E069's FM, G0, VM, VD and VR of the same lambda and seed and against
its own arm at the other seed, wherever those runs have results (per scene: 100 x (B_ref - B_run) / B_ref, positive =
the run codes fewer bits; mean +- SE (positive/n, range), and the total over the scenes).

    python -I e074_run_describe.py <lambda, e.g. 0.0001> <arm> <seed>
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path("/workspace/3DGS-Compression/outputs")


def stats(v):
    n = len(v)
    m = sum(v) / n
    se = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1) / n) if n > 1 else float("nan")
    return f"{m:+.3f} ± {se:.3f} ({sum(x > 0 for x in v)}/{n}, {min(v):+.3f}..{max(v):+.3f})"


def dev_geo(path: Path):
    if not (path / "results.json").exists():
        return None, None
    d = json.loads((path / "results.json").read_text())
    rec = d.get("fcgs_geo") or d["fcgs"]
    return rec, {sid: r["geo"] for sid, r in rec["dev"].items()}


def main():
    lam, arm, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    run, geo = dev_geo(ROOT / "E074" / "phase2" / f"lmb{lam}" / f"{arm}_seed{seed}")
    assert run is not None, "the run has no results"
    gauss = {sid: r["gaussians"] for sid, r in run["dev"].items()}
    bits = sum(g["ideal"] for g in geo.values())
    print(f"E074 {arm} lambda {lam} seed {seed}: dev {len(geo)} scenes, geo {bits / sum(gauss.values()):.3f} bits per "
          f"Gaussian; parameters {run.get('extra_parameters')}; train_seconds {run.get('train_seconds')}")
    refs = [("E069 FM", ROOT / "E069" / f"lmb{lam}" / f"FM_seed{seed}_80k")]
    refs += [(f"{a}", ROOT / "E074" / "phase2" / f"lmb{lam}" / f"{a}_seed{seed}")
             for a in ("G0", "VM", "VD", "VR") if a != arm]
    refs += [(f"{arm} seed {1 - seed}", ROOT / "E074" / "phase2" / f"lmb{lam}" / f"{arm}_seed{1 - seed}")]
    print("against (positive = this run fewer geo bits):")
    for name, path in refs:
        _, ref = dev_geo(path)
        if ref is None:
            print(f"  {name:12s} no results ({path.relative_to(ROOT)})")
            continue
        assert sorted(ref) == sorted(geo), name
        assert all(ref[s]["rows"] == geo[s]["rows"] for s in geo), name
        v = [100 * (ref[s]["ideal"] - geo[s]["ideal"]) / ref[s]["ideal"] for s in sorted(geo)]
        tr = sum(ref[s]["ideal"] for s in geo)
        print(f"  {name:12s} {stats(v)} total {100 * (tr - bits) / tr:+.3f} "
              f"(ref {tr / sum(gauss.values()):.3f} bits per Gaussian)")


if __name__ == "__main__":
    main()
