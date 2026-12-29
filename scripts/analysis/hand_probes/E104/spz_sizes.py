"""The real bytes of an SPZ file (version 4: one zstd stream of level 12 an attribute) at several of the format's settings for the harmonics' bits, dev's scenes by size. spz_sizes.py <scenes> <settings>"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "general_compressors"))
import spz as F
from gsclab import fcgs_bridge as fb
from gsclab.fcgs_train import scene_id, splits
torch.set_num_threads(2)
dev = sorted(splits()["dev"], key=lambda p: p.stat().st_size)
for k in sys.argv[1].split(","):
    ply = dev[int(k)]
    got = F.symbols(ply)
    sh = fb.read_gaussians_cpu(ply)[1][:, 3:48].numpy()
    fixed = {n: F.compressed(["zstd", "-12", "-q", "-c"], F.packed(n, v)) for n, v in got.items() if n != "sh"}
    N, line = len(sh), []
    for bits in sys.argv[2].split(","):
        one, more = (int(v) for v in bits.split("."))
        step = np.where(np.arange(45) < 9, 1 << (8 - one), 1 << (8 - more))
        q = np.clip((np.round(sh * 128).astype(np.int32) + 128 + step // 2) // step * step, 0, 255).astype(np.uint8)
        size = F.compressed(["zstd", "-12", "-q", "-c"], q.tobytes())
        line.append(f"{bits}: {(sum(fixed.values()) + size) / N:.2f} (sh {size / N:.2f})")
    print(scene_id(ply)[:12], N, "bytes a Gaussian:", "; ".join(line), "| the rest:", {n: round(v / N, 2) for n, v in fixed.items()}, flush=True)
