"""e093_where_share.py's rows once more, by their scene's number of parts, their part and their stage (CPU, a description). A part is 1,000,000 consecutive rows of the .ply, which 3DGS writes in the
order in which the Gaussians were born; inside a part FCGS's order is random. So the stages of one part differ in how much is decoded only, and two parts also in the age of their rows.

    e093_where_parts.py <folder of the look> <folder of dev's row files> [out.json]"""
import json
import sys
from pathlib import Path

import torch

STREAMS = ("fea", "feq", "geo")


def main() -> int:
    look, rows = Path(sys.argv[1]), Path(sys.argv[2])
    files = sorted(look.glob("*.pt"))
    scenes = {}
    for f in files:
        sid, part = f.stem.rsplit("_", 1)
        scenes.setdefault(sid, []).append(int(part))
    cell = {}
    for f in files:
        sid, part = f.stem.rsplit("_", 1)
        got, item = torch.load(f, weights_only=True), torch.load(rows / f.name, weights_only=True, mmap=True)
        for s in STREAMS:
            st, w = item[s]["f"]["stage"].clone().long(), got[s]["part_rows"] / got[s]["drawn"]
            for g in range(4):
                m = st == g
                c = cell.setdefault((len(scenes[sid]), int(part), g, s), [0.0, 0.0, 0])
                c[0] += w * got[s]["fm"][m].double().sum().item()
                c[1] += w * got[s]["head"][m].double().sum().item()
                c[2] += int(m.sum())
    out = []
    for s in (*STREAMS, "main"):
        print(f"\n{s}: saved of FM's bits, %, by stage (0 1 2 3)")
        for n in sorted({k[0] for k in cell}):
            line = f"  scenes of {n} part{'s' if n > 1 else ' '} ({sum(len(v) == n for v in scenes.values()):2}): "
            for p in range(n):
                vals = []
                for g in range(4):
                    cs = [cell[(n, p, g, t)] for t in (STREAMS if s == "main" else (s,))]
                    a, b = sum(c[0] for c in cs), sum(c[1] for c in cs)
                    vals.append(100 * (1 - b / a))
                    out.append({"parts": n, "part": p, "stage": g, "stream": s, "fm_bits": a, "saved": 1 - b / a})
                line += f"| {p}: " + " ".join(f"{v:5.1f}" for v in vals) + " "
            print(line)
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
