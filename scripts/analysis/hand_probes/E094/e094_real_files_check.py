"""E094's check before its test list is read (the addendum on real files): do the savings measured on the rapid codec's files (gsclab.fcgs_rapid through gsclab.fcgs_rate_files, codec=rapid) agree with
those of the registered measurement (gsclab.fcgs_final / gsclab.fcgs_fused, mode=scenes)?

Ten held-out scenes of E093 (heldout100f/8, the first ten: the list's 1st, 9th, ..., 73rd), lambda 4e-4, seed 0; FM, the head `still` and `learning`. Of both sides the saving of the main symbols against FM:
    (a) files: fea + feq + geo and what a file spends for them alone (gsclab.analysis.fcgs_rapid_rates.MAIN);
    (b) measured: the ideal bits, the only ones that E093's records hold of FM.
The line, fixed in the addendum: every file read back by another process, and the mean of (a) - (b) within +-0.1 points for both arms.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python scripts/analysis/hand_probes/E094/e094_real_files_check.py [<folder of the files' runs>]"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from gsclab.analysis.fcgs_posterior_source import STREAMS, cell, stats  # noqa: E402
from gsclab.analysis.fcgs_rapid_rates import MAIN, size  # noqa: E402

FILES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs/E094/rapid_check"
MEASURED = [ROOT / "outputs/E093" / f / "seed0/scenes.jsonl" for f in ("scenes", "scenes_fused")]
LINE = 0.1                                       # points
ARMS = {"still": lambda n: n != "FM" and n != "R" and "@" not in n, "learning": lambda n: "@" in n}


def runs(arm: str, mode: str) -> dict:
    return json.loads((FILES / arm / mode / "results.json").read_text())["fcgs"]["scenes"]


def measured() -> dict:
    out = {}
    for path in MEASURED:
        for line in path.read_text().splitlines() if path.exists() else ():
            row = json.loads(line)
            out[row["scene"]] = row["record"]
    return out


def main() -> None:
    old, files, back = measured(), {a: runs(a, "encode") for a in ("FM", *ARMS)}, {a: runs(a, "decode") for a in ("FM", *ARMS)}
    scenes = sorted(set.intersection(*(set(v) for v in files.values())) & set(old))
    print(f"{len(scenes)} scenes of {len(files['FM'])}; read back and equal:", {a: f"{sum(bool(r['all_equal']) for r in v.values())}/{len(v)}" for a, v in back.items()})
    name = {a: next(n for n in old[scenes[0]]["fea"]["ideal"] if test(n)) for a, test in ARMS.items()}
    ideal = lambda sid, n, ks: sum(old[sid][s]["ideal"][n] for s in ks) / 8      # noqa: E731
    print("\nA file's bytes against the ideal bits (%), and the saving against FM (%): files, measured, files - measured (points)")
    print("| arm | what | " + " | ".join(("file / ideal - 1", "files", "measured", "difference", "farthest")) + " |\n" + "|---" * 7 + "|")
    good = {}
    for arm, n in {"FM": "FM", **name}.items():
        for what, keys, ks in (("main", MAIN, STREAMS), *((s, (s,), (s,)) for s in STREAMS)):
            over = stats([100 * (size(files[arm][sid], keys) / ideal(sid, n, ks) - 1) for sid in scenes])
            if arm == "FM":
                print(f"| FM | {what} | {cell(over)} | | | | |")
                continue
            a = [100 * (1 - size(files[arm][sid], keys) / size(files["FM"][sid], keys)) for sid in scenes]
            b = [100 * (1 - ideal(sid, n, ks) / ideal(sid, "FM", ks)) for sid in scenes]
            d = [x - y for x, y in zip(a, b)]
            print(f"| {arm} | {what} | {cell(over)} | {cell(stats(a))} | {cell(stats(b))} | {cell(stats(d))} | {max(d, key=abs):+.3f} |")
            if what == "main":
                good[arm] = abs(stats(d)["mean"]) <= LINE
    print("\nlearning against still (%): files", cell(stats([100 * (1 - size(files["learning"][s], MAIN) / size(files["still"][s], MAIN)) for s in scenes])),
          "measured", cell(stats([100 * (1 - ideal(s, name["learning"], STREAMS) / ideal(s, name["still"], STREAMS)) for s in scenes])))
    equal = all(r["all_equal"] for v in back.values() for r in v.values()) and all(set(v) == set(files[a]) for a, v in back.items())
    print(f"\nEvery file read back: {equal}. Within {LINE} points: {good}. The line {'holds' if equal and all(good.values()) and len(scenes) == len(files['FM']) else 'does not hold (or scenes are missing)'}.")


if __name__ == "__main__":
    main()
