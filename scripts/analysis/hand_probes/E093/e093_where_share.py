"""How the final head's saving grows with the share of the scene that is decoded (a description, CPU): the rows of e093_where_rows.py's look, put in order of the share of their scene's rows of the
same stream that were decoded before the middle of their stage (parts in order, a part's four stages in order). Every drawn row counts as often as its part has rows for one drawn.

    e093_where_share.py <folder of the look> <folder of dev's row files> [out.json]"""
import json
import sys
from pathlib import Path

import torch

STREAMS = ("fea", "feq", "geo")
CUTS = (0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001)


def main() -> int:
    look, rows = Path(sys.argv[1]), Path(sys.argv[2])
    files = sorted(look.glob("*.pt"))
    got = {f.stem: torch.load(f, weights_only=True) for f in files}
    stage = {}
    for f in files:                                                      # (mapped: only the stages are read)
        item = torch.load(rows / f.name, weights_only=True, mmap=True)
        stage[f.stem] = {s: item[s]["f"]["stage"].clone().long() for s in STREAMS}
    scenes = {}
    for stem in got:
        sid, part = stem.rsplit("_", 1)
        scenes.setdefault(sid, []).append(int(part))
    out = {"cuts": list(CUTS)}
    for s in STREAMS:
        share, w, fm, head = [], [], [], []
        for sid, parts in scenes.items():
            assert sorted(parts) == list(range(len(parts))), sid
            total = sum(got[f"{sid}_{p}"][s]["part_rows"] for p in parts)
            before = 0
            for p in sorted(parts):
                d, st = got[f"{sid}_{p}"][s], stage[f"{sid}_{p}"][s]
                assert len(st) == len(d["fm"])
                n = torch.bincount(st, minlength=4).double() / len(st)          # (the drawn rows are a fair sample of the part's: the stages' shares)
                start = torch.cat([torch.zeros(1, dtype=torch.float64), n.cumsum(0)[:-1]])
                share.append((before + (start + n / 2)[st] * d["part_rows"]) / total)
                w.append(torch.full((len(st),), d["part_rows"] / d["drawn"], dtype=torch.float64))
                fm.append(d["fm"].double().sum(-1))
                head.append(d["head"].double().sum(-1))
                before += d["part_rows"]
        share, w, fm, head = map(torch.cat, (share, w, fm, head))
        out[s] = []
        for a, b in zip(CUTS, CUTS[1:]):
            m = (share >= a) & (share < b)
            if m.any():
                x, y = (w[m] * fm[m]).sum().item(), (w[m] * head[m]).sum().item()
                out[s].append({"from": a, "to": min(b, 1.0), "mean_share": ((share[m] * w[m]).sum() / w[m].sum()).item(), "rows": w[m].sum().item(), "fm_bits": x, "head_bits": y, "saved": 1 - y / x})
        print(f"{s}: " + "  ".join(f"{100 * r['mean_share']:.0f} %: {100 * r['saved']:.1f}" for r in out[s]))
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
