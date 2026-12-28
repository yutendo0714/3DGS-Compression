"""The head with FM's errors kept beside the candidates' symbols (E) or without them (V), before and after the parts A and T were added: does the sign of V - E come from the kept errors, or from what else
changed between E092's full head and E093's? (The outside review of 2026-12-28, section 5 b: an exploratory breakdown, no verdict.) Dev's 20 scenes, the drawn rows, ideal bits, the same rows for all
four; one training a head, seed <seed>.

    e093_two_by_two.py [seed]           reads outputs/E092/stage1/R/seed<s>/results.json and outputs/E093/head/seed<s>/results.json"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from gsclab.analysis.fcgs_learning_head import STREAMS, dev_bits, dev_savings      # noqa: E402

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
before, after = ROOT / f"outputs/E092/stage1/R/seed{seed}/results.json", ROOT / f"outputs/E093/head/seed{seed}/results.json"
rows = [json.loads(p.read_text())["fcgs"]["dev_rows"] for p in (before, after)]
assert list(rows[0]) == list(rows[1]), "other scenes"
for sid in rows[0]:                                                     # (the same rows: FM's bits agree)
    a, b = (dev_bits(r[sid], "FM") for r in rows)
    assert abs(a - b) <= 1e-6 * a, (sid, a, b)


def stats(v: list) -> str:
    n, m = len(v), sum(v) / len(v)
    se = (sum((x - m) ** 2 for x in v) / (n - 1) / n) ** 0.5
    return f"{m:+7.3f} ± {se:.3f} ({sum(x > 0 for x in v)}/{n})"


print(f"seed {seed}, {len(rows[0])} dev scenes; what each takes off FM, points of FM's bits")
for name, streams in (("main", STREAMS), *((s, (s,)) for s in STREAMS)):
    got = {(f, w): dev_savings(p, n, streams) for w, p, tail in (("without A, T", before, ""), ("with A, T", after, "+AT")) for f, n in (("E", "EPADKGL.att" + tail), ("V", "VPADKGL.att" + tail))}
    diff = {w: [v - e for v, e in zip(got["V", w], got["E", w])] for w in ("without A, T", "with A, T")}
    print(f"{name:5}" + "".join(f"\n      {w:13} E {stats(got['E', w])}   V {stats(got['V', w])}   V - E {stats(diff[w])}" for w in diff)
          + f"\n      difference of the differences {stats([b - a for a, b in zip(*diff.values())])}")
