"""E091's hand probe 18 (registered 12-26 17:46, extended 20:04): the refined variants of E092's head beside it on dev's drawn rows (ideal bits; every part's rows scaled to all of the part's; points
of FM's bits, mean +- SE over the 20 scenes, scenes with a gain), and the reading fixed before the training.

Usage: python e092_refined_summary.py <results.json of gsclab.fcgs_refined_train> [base arm]"""
import json
import statistics as st
import sys

STREAMS = ("fea", "feq", "geo")
BASE, FULL, WIDE, SINGLE, PLAIN = "EPADKGL.att", "+AJT", "+W", ("+A", "+J", "+T"), "EPADKG.att"


def bits(parts: list, name: str, streams=STREAMS, stages=range(4)) -> float:
    return sum((sum(p[s]["bits"][name][t] for t in stages) + (p[s].get("fm0", 0.0) if 0 in stages else 0.0)) * p[s]["part_rows"] / p[s]["drawn"] for p in parts for s in streams)


def text(v: list) -> str:
    return f"{st.mean(v):+.3f} ± {st.stdev(v) / len(v) ** 0.5:.3f} ({sum(x > 0 for x in v)}/{len(v)})"


def main() -> None:
    r = json.load(open(sys.argv[1]))["fcgs"]
    base, scenes = sys.argv[2] if len(sys.argv) > 2 else BASE, r["dev_rows"]
    arms = list(next(iter(scenes.values()))[0]["geo"]["bits"])

    def less(arm: str, ref: str, streams=STREAMS, stages=range(4)) -> list:
        return [100 * (bits(p, ref, streams, stages) - bits(p, arm, streams, stages)) / bits(p, "FM", streams, stages) for p in scenes.values()]

    print(f"{len(scenes)} dev scenes, {sum(len(p) for p in scenes.values())} parts; training {r['train_seconds']:.0f} s, peak {r['peak_gib']} GiB")
    print("| less than | arm | main | " + " | ".join(STREAMS) + " | parameters |\n|---|---|---|" + "---|" * (len(STREAMS) + 1))
    for ref in ("FM", base):
        for a in arms:
            if a not in ("FM", "M", ref):
                print(f"| {ref} | {a} | " + " | ".join(text(less(a, ref, ss)) for ss in (STREAMS, *((s,) for s in STREAMS))) + f" | {sum(r['parameters'][a].values()):,} |" if a in r["parameters"] else f"| {ref} | {a} |")
    print("by stage, less than " + base + ": " + "; ".join(f"{a} " + ", ".join(f"{t} {st.mean(less(a, base, STREAMS, [t])):+.3f}" for t in range(4)) for a in arms if a not in ("FM", "M", base)))
    if base + FULL not in arms:
        return
    g = {k: less(base + k, base) for k in (*SINGLE, WIDE, FULL)}
    mean = {k: st.mean(v) for k, v in g.items()}
    se = {k: st.stdev(v) / len(v) ** 0.5 for k, v in g.items()}
    paired = [a - b for a, b in zip(g[FULL], g[WIDE])]
    print("\nreading fixed on 12-26 17:46: g(+AJT) >= 0.4, > 2 SE and > g(+W) -> a candidate for the next head; single pieces with g < 0.1 or within 2 SE leave")
    print("  g(+AJT) - g(+W), paired: " + text(paired))
    if mean[WIDE] >= mean[FULL]:
        print("  g(+W) >= g(+AJT): an effect of size, not of the pieces")
    if mean[FULL] >= 0.4 and mean[FULL] > 2 * se[FULL] and mean[FULL] > mean[WIDE]:
        stay = [k for k in SINGLE if mean[k] >= 0.1 and mean[k] > 2 * se[k]]
        print(f"  a candidate for the next head; its pieces that stay: {stay}, that leave: {[k for k in SINGLE if k not in stay]}")
    else:
        print("  the head keeps E092's form; learning while decoding comes first")
    if PLAIN in arms:
        print("  the local regression L (described only): " + text(less(base, PLAIN)))


if __name__ == "__main__":
    main()
