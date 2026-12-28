"""The table of e093_collapse_rows.py's look (CPU): what each change of the coded mixture costs, in points of FM's main bits (dev's scenes, mean and standard error).

    e093_collapse_table.py <folder> [out.json]

A part's drawn rows stand for all of its rows (part_rows / drawn); a scene's bits are the sums over its parts, S(variant) = 100 (FM - variant) / FM, and the loss of a variant is S(whole) - S(variant).
`main` takes the three streams together."""
import json
import sys
from pathlib import Path

STREAMS = ("fea", "feq", "geo")


def scenes_of(folder: Path) -> dict:
    """{scene: {stream: {name: bits}}} (and the rows, under "rows")."""
    out = {}
    for path in sorted(folder.glob("*.json")):
        scene = out.setdefault(path.stem.rpartition("_")[0], {s: {} for s in STREAMS})
        for s, r in json.loads(path.read_text()).items():
            w = r["part_rows"] / r["drawn"]
            for k, v in r.items():
                if isinstance(v, list):
                    scene[s][k] = scene[s].get(k, 0.0) + w * (sum(v) if not k.startswith(("share_", "mass_", "copies_that")) else sum(v) / len(v))
            scene[s]["rows"] = scene[s].get("rows", 0.0) + w * r["rows"]
    return out


def mean_se(v: list) -> tuple:
    m = sum(v) / len(v)
    return m, (sum((a - m) ** 2 for a in v) / (len(v) - 1) / len(v)) ** 0.5


def main() -> int:
    data = scenes_of(Path(sys.argv[1]))
    names = [k for k in next(iter(data.values()))["fea"] if k not in ("rows", "fm") and not k.startswith(("share_", "mass_", "copies_that"))]
    saved = {}
    for scene, by in data.items():
        for s in (*STREAMS, "main"):
            of = STREAMS if s == "main" else (s,)
            fm = sum(by[a]["fm"] for a in of)
            for k in names:
                saved.setdefault((k, s), []).append(100 * (fm - sum(by[a][k] for a in of)) / fm)
    out = {"scenes": len(data), "saved": {}, "loss": {}, "points_of_main": {}, "shares": {}}
    print(f"{len(data)} scenes; S(whole), % of FM's bits: " + ", ".join("%s %.3f +- %.3f" % (s, *mean_se(saved["whole", s])) for s in ("main", *STREAMS)))
    print("loss of | main (points) | scenes that lose | " + " | ".join(STREAMS))
    for k in names:
        row = {s: mean_se([a - b for a, b in zip(saved["whole", s], saved[k, s])]) for s in ("main", *STREAMS)}
        out["saved"][k] = {s: mean_se(saved[k, s]) for s in ("main", *STREAMS)}
        out["loss"][k] = row
        worse = sum(a > b for a, b in zip(saved["whole", "main"], saved[k, "main"]))
        print(f"{k:16} | {row['main'][0]:+.3f} +- {row['main'][1]:.3f} | {worse:2d} | " + " | ".join(f"{row[s][0]:+.3f} +- {row[s][1]:.3f}" for s in STREAMS))
        out["points_of_main"][k] = {s: mean_se([100 * (by[s][k] - by[s]["whole"]) / sum(by[a]["fm"] for a in STREAMS) for by in data.values()])[0] for s in STREAMS}
    print("the same losses as parts of main's points: " + "; ".join(f"{k} " + "/".join(f"{out['points_of_main'][k][s]:+.3f}" for s in STREAMS) for k in names if k != "whole"))
    print("share of the mixture before the symbol is known -> of its probability after (mean over the scenes, all channels alike):")
    for s in STREAMS:
        rows = {k: mean_se([by[s][k] / by[s]["rows"] for by in data.values()])[0] for k in next(iter(data.values()))[s] if k.startswith(("share_", "mass_", "copies_that"))}
        out["shares"][s] = rows
        print(f"  {s}: " + ", ".join(f"{k} {rows['share_' + k]:.3f} -> {rows['mass_' + k]:.3f}" for k in ("fm", "copies", "averages", "regressions")) + f"; copies that count {rows['copies_that_count']:.1f}")
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
