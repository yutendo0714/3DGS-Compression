"""E099, a description (docs/experiments/E099_fcgs_without_fm.md): what one fixed mixture a channel needs on dev's drawn rows, against FM. Reads only the symbols and FM's mixtures of the
row files (E092's, memory R), on the CPU.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python scripts/analysis/hand_probes/E099/e099_marginal_bits.py <seed> [out.json]
"""
import json
import sys
from pathlib import Path

import torch

from gsclab.fcgs_error_memory import STREAMS, mixture_bits

ROOT = Path(__file__).resolve().parents[4]


def main(seed: int, out: str | None) -> None:
    torch.set_num_threads(2)
    mix = torch.load(ROOT / f"outputs/E099/marginals/seed{seed}.pt", weights_only=True)["mixtures"]
    folder = ROOT / f"outputs/E092/rows/R/seed{seed}/dev"
    per = {}
    for done in sorted(folder.glob("*.done")):
        scene, tot = done.name.split(".")[0], {s: [0.0, 0.0] for s in STREAMS}
        for name in json.loads(done.read_text())["files"]:
            item = torch.load(folder / name, mmap=True, weights_only=True, map_location="cpu")
            for s in STREAMS:
                v, f = item[s], item[s]["f"]
                x, scale = v["x"].float(), v["part_rows"] / v["drawn"]
                own = mixture_bits(x, mix[s]["m"][None], mix[s]["ls"][None].exp(), mix[s]["lw"][None].exp())
                fm = mixture_bits(x, f["m"].clone(), f["ls"].exp(), f["lw"].exp())
                tot[s][0] += float(own.double().sum()) * scale
                tot[s][1] += float(fm.double().sum()) * scale
        per[scene] = tot
    lines = {}
    for s in (*STREAMS, "all"):
        ks = STREAMS if s == "all" else (s,)
        cut = torch.tensor([100 * (1 - sum(t[k][0] for k in ks) / sum(t[k][1] for k in ks)) for t in per.values()], dtype=torch.float64)
        lines[s] = [float(cut.mean()), 2 * float(cut.std() / len(cut) ** 0.5), float(cut.min()), float(cut.max())]
        print(f"{s:4s} {lines[s][0]:+8.2f} +- {lines[s][1]:.2f} (2 SE) % of FM's bits, scenes {lines[s][2]:+.1f} to {lines[s][3]:+.1f}")
    if out:
        Path(out).write_text(json.dumps({"seed": seed, "scenes": len(per), "savings": lines, "bits": per}, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None)
