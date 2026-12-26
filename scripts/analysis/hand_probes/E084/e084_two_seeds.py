"""E084 phase 1, descriptive: an arm against another one (or FM) in both seeds, per scene, and the arm's seed 1 against its seed 0 on the same rows.

    .venv/bin/python -I e084_two_seeds.py <phase1 dir> <arm> <FM or another arm> [...]
"""
import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("e084_arm_describe", Path(__file__).with_name("e084_arm_describe.py"))
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)


def line(label, per):
    m, se, pos, n, lo, hi = D.stats(per)
    loo = min((sum(per) - v) / (n - 1) for v in per)
    return f"  {label} {m:+.3f} ± {se:.3f} ({pos}/{n}, {lo:+.3f}..{hi:+.3f}, LOO min {loo:+.3f}, mean/2SE {m / (2 * se):.1f})"


def main(argv):
    phase1, arm, others = Path(argv[0]), argv[1], argv[2:]
    a = [D.load(phase1, arm, s) for s in (0, 1)]
    scenes = sorted(a[0]["dev"])
    for ref in others:
        b = [None, None] if ref == "FM" else [D.load(phase1, ref, s) for s in (0, 1)]
        for name, stream in (("main", None), *((s, s) for s in D.STREAMS)):
            pers = [D.compare(a[s], b[s], scenes, stream)[0] for s in (0, 1)]
            for s in (0, 1):
                print(line(f"{arm} vs {ref}, {name}: seed {s}", pers[s]))
            print(line(f"{arm} vs {ref}, {name}: two seeds' mean", [(u + v) / 2 for u, v in zip(*pers)]))
    print(f"  {arm} rows, seed 1 == seed 0:", all(a[0]["dev"][i][s]["rows"] == a[1]["dev"][i][s]["rows"] for i in scenes for s in D.STREAMS))
    for name, stream in (("main", None), *((s, s) for s in D.STREAMS)):
        per, total = D.compare(a[1], a[0], scenes, stream)
        print(line(f"{arm} seed 1 vs seed 0 (positive = seed 1 fewer), {name}:", per) + f" total {total:+.3f}")
    for s in (0, 1):
        last = json.loads((phase1 / f"{arm}_seed{s}_40k" / "metrics.jsonl").read_text().splitlines()[-1])
        print(f"  learning curve's dev check at {last['iteration']:,}: {arm} seed {s} saving vs FM {last['test_dev_saving']:.3f} %")


if __name__ == "__main__":
    main(sys.argv[1:])
