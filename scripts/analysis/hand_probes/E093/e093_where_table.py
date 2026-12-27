"""The tables of e093_where_rows.py's look (CPU): how the final head's gain is spread over the rows, over the certainty of the copy's source, over the closeness of the best candidate and over the
channels. All shares are of the bits saved against FM, every drawn row counted as often as its part has rows for one drawn.

    e093_where_table.py <folder> [out.json]"""
import json
import sys
from pathlib import Path

import torch

STREAMS = ("fea", "feq", "geo")
SPREAD = (0, 1.2, 2, 4, 8, 16, 32, 65)
CLASSES = {"fea": {"all 16": list(range(16))},
           "feq": {"DC": [0, 1, 2], "degree 1": list(range(3, 12)), "degree 2": list(range(12, 27)), "degree 3": list(range(27, 48)),
                   "red": list(range(0, 48, 3)), "green": list(range(1, 48, 3)), "blue": list(range(2, 48, 3))},
           "geo": {"opacity": [0], "scale": [1, 2, 3], "rotation": [4, 5, 6, 7]}}


def weighted_quantile(v: torch.Tensor, w: torch.Tensor, q: float) -> float:
    order = v.argsort()
    c = w[order].cumsum(0)
    return v[order][torch.searchsorted(c, q * c[-1]).clamp(max=len(v) - 1)].item()


def main() -> int:
    files = sorted(Path(sys.argv[1]).glob("*.pt"))
    items = [torch.load(f, weights_only=True) for f in files]
    print(f"{len(files)} files")
    out = {}
    for s in STREAMS:
        per = [d[s] for d in items]
        w = torch.cat([torch.full((len(p["x"]),), p["part_rows"] / p["drawn"], dtype=torch.float64) for p in per])
        cat = {k: torch.cat([p[k] for p in per]).double() for k in ("fm", "head", "spread", "top", "same", "near", "chance", "bare", "lead_step", "lead", "logd_lead", "log_d2_1")}
        fm, head = cat["fm"].sum(-1), cat["head"].sum(-1)
        saved, bits = (fm - head) * w, fm * w
        total = saved.sum()
        order = (fm - head).argsort(descending=True)
        cum_rows, cum = w[order].cumsum(0) / w.sum(), saved[order].cumsum(0) / total
        half = {p: cum[torch.searchsorted(cum_rows, p)].item() for p in (0.1, 0.2, 0.3, 0.5)}
        out[s] = {"rows": len(w), "fm_bits": (bits.sum() / w.sum()).item(), "saved_percent": (100 * total / bits.sum()).item(), "top_rows_share": half,
                  "worse_rows": (w[fm < head].sum() / w.sum()).item(), "worse_loss": (saved[fm < head].sum() / total).item()}
        print(f"\n== {s}: {len(w)} rows, FM {out[s]['fm_bits']:.1f} bits a row, saved {out[s]['saved_percent']:.2f} %; the best rows' share of the saving: "
              + ", ".join(f"{100 * p:.0f} % of rows {100 * v:.0f} %" for p, v in half.items()) + f"; rows that lose {100 * out[s]['worse_rows']:.1f} % ({100 * out[s]['worse_loss']:.1f} % of the saving)")
        out[s]["by_spread"] = []
        print("   candidates left | rows % | saving % | FM bits | saved of FM's % | leader's symbols equal % | within one step %")
        for a, b in zip(SPREAD, SPREAD[1:]):
            m = (cat["spread"] >= a) & (cat["spread"] < b)
            if m.sum() == 0:
                continue
            equal, one = ((cat["lead_step"][m] < t).double().mean(-1) @ w[m] / w[m].sum() for t in (0.5, 1.5))
            r = {"from": a, "to": b, "rows": (w[m].sum() / w.sum()).item(), "saving": (saved[m].sum() / total).item(), "fm": (bits[m].sum() / w[m].sum()).item(),
                 "saved": (saved[m].sum() / bits[m].sum()).item(), "equal": equal.item(), "within_one": one.item()}
            out[s]["by_spread"].append(r)
            print(f"   {a:4} - {b:4} | {100 * r['rows']:5.1f} | {100 * r['saving']:5.1f} | {r['fm']:6.1f} | {100 * r['saved']:5.1f} | {100 * r['equal']:5.1f} | {100 * r['within_one']:5.1f}")
        out[s]["by_chance"] = []
        for q in (0.001, 0.01, 0.1):
            t = weighted_quantile(cat["chance"], w, q)
            m = cat["near"] < t
            r = {"chance": q, "rows": (w[m].sum() / w.sum()).item(), "saving": (saved[m].sum() / total).item(), "saved": (saved[m].sum() / bits[m].sum()).item() if m.any() else None,
                 "saved_without": (saved[~m].sum() / bits[~m].sum()).item()}
            out[s]["by_chance"].append(r)
            print(f"   a candidate closer than {100 * q:.1f} % of other rows' best ones: {100 * r['rows']:.1f} % of the rows, {100 * r['saving']:.1f} % of the saving"
                  + (f", {100 * r['saved']:.1f} % off their bits" if r["saved"] is not None else "") + f" (the other rows: {100 * r['saved_without']:.1f} % off theirs)")
        out[s]["by_leader"] = []
        print("   the leading candidate is the n-th nearest | rows % | saved of FM's %")
        for a, b in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64)):
            m = (cat["lead"] >= a) & (cat["lead"] < b)
            r = {"from": a + 1, "to": b, "rows": (w[m].sum() / w.sum()).item(), "saved": (saved[m].sum() / bits[m].sum()).item()}
            out[s]["by_leader"].append(r)
            print(f"   {a + 1:3} - {b:3} | {100 * r['rows']:5.1f} | {100 * r['saved']:5.1f}")
        out[s]["by_gap"] = []
        cuts = [weighted_quantile(cat["log_d2_1"], w, q) for q in (0, 0.2, 0.4, 0.6, 0.8, 1)]
        print("   rows in fifths by the distance to the nearest decoded row (near to far): saved of FM's % " , end="")
        for a, b in zip(cuts, cuts[1:]):
            m = (cat["log_d2_1"] >= a) & (cat["log_d2_1"] <= b)
            out[s]["by_gap"].append({"log_d2_from": a, "log_d2_to": b, "saved": (saved[m].sum() / bits[m].sum()).item()})
            print(f"{100 * out[s]['by_gap'][-1]['saved']:.1f} ", end="")
        print()
        n = torch.cat([torch.full((len(p["x"]),), int(f.stem.rsplit("_", 1)[1])) for f, p in zip(files, per)])
        out[s]["by_part"] = {}
        print("   by the part's place in its scene: ", end="")
        for part in range(5):
            m = n == part
            if m.any():
                out[s]["by_part"][part] = {"files": sum(f.stem.endswith(f"_{part}") for f in files), "saved": (saved[m].sum() / bits[m].sum()).item()}
                print(f"{part}: {100 * out[s]['by_part'][part]['saved']:.1f} % ({out[s]['by_part'][part]['files']} files) ", end="")
        print()
        out[s]["by_class"] = {}
        for name, cols in CLASSES[s].items():
            a, b = (cat[k][:, cols].sum(-1) @ w / w.sum() for k in ("fm", "head"))
            out[s]["by_class"][name] = {"fm": a.item(), "head": b.item()}
            print(f"   {name:9}: FM {a.item():6.2f} bits a row ({a.item() / len(cols):.2f} a channel), head {b.item():6.2f}, saved {100 * (1 - b.item() / a.item()):5.1f} %, {100 * (a - b).item() / (total / w.sum()).item():5.1f} % of the stream's saving")
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
