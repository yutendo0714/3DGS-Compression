"""The length trials of E092 (e092_length.sh) on dev's drawn rows: every run's saving over FM and M, and the runs against each other,
in points of FM's main bits (each stream's drawn rows scaled to its real ones), paired over the scenes (mean +- SE, scenes with a gain).

Usage: python e092_length_summary.py <run folder>[:<arm>]=<label> ... [-- <label a> <label b> ...]
(pairs: a less than b; the arm may be left out when the run has one; M is the mixture of a run over the memory M)
"""
import json
import statistics as st
import sys
from pathlib import Path

STREAMS = ("fea", "feq", "geo")


def text(v: list) -> str:
    return f"{st.mean(v):+.3f} ± {st.stdev(v) / len(v) ** 0.5:.3f} ({sum(x > 0 for x in v)}/{len(v)})"


def main() -> None:
    args = sys.argv[1:]
    at = args.index("--") if "--" in args else len(args)
    runs, pairs = [a.split("=") for a in args[:at]], args[at + 1:]
    rows, seconds, fm = {}, {}, None
    for folder, label in runs:
        folder, _, arm = folder.partition(":")
        info = json.loads((Path(folder) / "results.json").read_text())["fcgs"]
        if not arm:
            (arm,) = info["arms"]
        rows[label], seconds[label] = {}, info["train_seconds"]
        for name, key in ((label, arm), ("FM", "FM"), *((("M", "M"),) if info["memory"] == "M" else ())):
            rows[name] = {sid: {s: sum((sum(p[s]["bits"][key]) + p[s]["fm0"]) * p[s]["part_rows"] / p[s]["drawn"] for p in parts) for s in STREAMS}
                          for sid, parts in info["dev_rows"].items()}
        off = 0.0 if fm is None else max(abs(rows["FM"][i][s] / fm[i][s] - 1) for i in fm for s in STREAMS)
        assert fm is None or (set(fm) == set(rows["FM"]) and off < 2e-4), (label, off)        # the same rows in every run
        fm = fm or rows["FM"]

    def points(ref: str, arm: str, ss) -> list:
        return [100 * sum(rows[ref][i][s] - rows[arm][i][s] for s in ss) / sum(fm[i][s] for s in ss) for i in fm]

    print("| less than | run | main | " + " | ".join(STREAMS) + " | training (s) |\n|---|---|---|" + "---|" * (len(STREAMS) + 1))
    todo = [(ref, label) for _, label in runs for ref in ("FM", "M") if ref in rows] + [(pairs[i + 1], pairs[i]) for i in range(0, len(pairs), 2)]
    for ref, label in todo:
        print(f"| {ref} | {label} | " + " | ".join(text(points(ref, label, ss)) for ss in (STREAMS, *((s,) for s in STREAMS)))
              + f" | {seconds.get(label, '')} |")


if __name__ == "__main__":
    main()
