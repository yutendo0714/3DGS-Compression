"""E100's comparison without any head: what the symbols of SPZ cost as the format writes them (version 3: gzip over everything; version 4: one zstd stream of level 12 an attribute; the points in the .ply's
order) and as the best general compressors here write them (xz, zstd, bzip2, 7-Zip's PPMd; the rows along the Morton curve of the decoded positions; channel after channel, or a row's channels together).

    e100_other_coders.py <out.json> [<scene set>, default official@5/10] [scene prefix]          on the CPU; finished scenes are kept

For E100's criterion the best general compressor is chosen per scene and stream after the fact, tool and layout, which favours it."""
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[4] / "src"), str(HERE.parents[1] / "general_compressors")]
import general as G  # noqa: E402
import spz as Z  # noqa: E402

from gsclab import fcgs_bridge as fb  # noqa: E402
from gsclab import fcgs_without_fm as WF  # noqa: E402
from gsclab import spz_base as SB  # noqa: E402
from gsclab.fcgs_train import scene_id  # noqa: E402


def measured(ply: Path) -> dict:
    n_xyz, fea = fb.read_gaussians_cpu(ply)
    got, own = SB.symbols(n_xyz.numpy(), fea.numpy()), Z.symbols(ply)
    near, n = G.morton(got["at"].astype(np.float64)), len(n_xyz)
    whole = b"".join(Z.packed(k, own[k]) for k in ("positions", "alphas", "colors", "scales", "rotations", "sh"))
    rec = {"gaussians": n, "ply": ply.stat().st_size, "spz3": Z.compressed(["gzip", "-6", "-c"], whole), "spz4": {k: Z.compressed(["zstd", "-12", "-q", "-c"], Z.packed(k, v)) for k, v in own.items()}}
    for s in SB.STREAMS:
        x = got[s][near]
        rec[s] = {"histograms": G.marginal(x) / 8, **{f"{tool} {layout}": G.size(tool, G.laid(x, layout)) for tool in (*G.TOOLS, "ppmd") for layout in ("planes", "rows")}}
    return rec


def main() -> None:
    out, name = Path(sys.argv[1]), (sys.argv[2:] or ["official@5/10"])[0]
    torch.set_num_threads(2)
    found = json.loads(out.read_text()) if out.exists() else {}
    for ply in WF.plys_of(name):
        sid = scene_id(ply)
        if sid in found or not sid.startswith((sys.argv[3:] or [""])[0]):
            continue
        t0 = time.time()
        found[sid] = rec = measured(ply)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(found, indent=1))
        n = rec["gaussians"]
        best = {s: min((v, k) for k, v in rec[s].items() if k != "histograms") for s in SB.STREAMS}
        print(f"{sid[:12]} {n} {time.time() - t0:.0f} s, at most {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.1f} GiB held; bytes a Gaussian: SPZ 3 {rec['spz3'] / n:.2f}, SPZ 4 {sum(rec['spz4'].values()) / n:.2f} (positions {rec['spz4']['positions'] / n:.2f}); best general coders "
              + ", ".join(f"{s} {v / n:.2f} ({k})" for s, (v, k) in best.items()) + "; histograms " + ", ".join(f"{s} {rec[s]['histograms'] / n:.2f}" for s in SB.STREAMS), flush=True)


if __name__ == "__main__":
    main()
