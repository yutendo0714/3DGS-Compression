"""E091 hand probe 5 on dev: what the components found by the row's decoded symbols save over EPA, in points of FM's bits of the rows
with a memory (the main symbols: each stream's drawn rows scaled to its real ones), paired over the scenes (mean +- SE, scenes with
a gain); then the reading fixed on 12-26 02:59.

Usage: python e091_scene_match_summary.py e091_scene_match.json
"""
import json
import statistics as st
import sys


def text(v: list) -> str:
    return f"{st.mean(v):+.3f} ± {st.stdev(v) / len(v) ** 0.5:.3f} ({sum(x > 0 for x in v)}/{len(v)})"


def main() -> None:
    res = json.load(open(sys.argv[1]))
    streams, scenes = res["streams"], res["scenes"]

    def points(over: str | None, name: str, ss) -> list:
        """Per scene: bits `name` saves (over the arm `over`), in points of FM's."""
        out = []
        for i in scenes:
            fm = sum(streams[s][i]["scale"] * streams[s][i]["fm"] for s in ss)
            got = sum(streams[s][i]["scale"] * (streams[s][i][name] - (streams[s][i][over] if over else 0)) for s in ss)
            out.append(100 * got / fm)
        return out

    print(f"{len(scenes)} dev scenes (first parts, the drawn rows of stages 1-3); points of FM's bits of these rows")
    print("| less than | components | main | " + " | ".join(streams) + " |\n|---|---|---|" + "---|" * len(streams))
    for over, name in ((None, "near"), (None, "far"), (None, "both"), ("near", "both"), ("near", "far")):
        print(f"| {over or 'EPA'} | {name} | " + " | ".join(text(points(over, name, ss)) for ss in (list(streams), *([s] for s in streams))) + " |")
    for s, per in streams.items():
        share = [st.mean(per[i]["far_is_near"][b] for i in scenes) for b in range(len(per[scenes[0]]["far_is_near"]))]
        print(f"{s}: share of rows whose best row of the whole part is one of the 64 nearest, before block 1, 2, ...: " + " ".join(f"{x:.2f}" for x in share))
        blocks = [st.mean(100 * per[i]["both_by_block"][b] / per[i]["fm"] for i in scenes) for b in range(len(per[scenes[0]]["both_by_block"]))]
        print(f"{s}: 'both' by block (% of FM's bits of the stream): " + " ".join(f"{x:+.2f}" for x in blocks))
    v = points("near", "both", list(streams))
    holds = st.mean(v) >= 0.3 and st.mean(v) > 2 * st.stdev(v) / len(v) ** 0.5
    print(f"\nreading fixed on 12-26 02:59: both - near {text(v)}, mark 0.3: "
          + ("a search of the whole decoded scene by content joins the design" if holds else "the 64 nearest rows suffice"))


if __name__ == "__main__":
    main()
