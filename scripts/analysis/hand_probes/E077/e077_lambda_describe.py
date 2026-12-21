"""E077 phase 2, descriptive (one lambda, before all 24 runs are in): every pair the note compares, per seed and the
two seeds averaged, on heldout100b's 100 scenes, with gsclab.analysis.fcgs_token's own definitions (bits = the main
symbols' bits plus their tokens' bits; s_i = 100 (B_ref - B_arm) / B_ref per scene; mean +- SE over scenes, the
number of positive scenes, the total over scenes). Ideal and arithmetic-coded bits, per stream; the token share and
coded / ideal per run.

    .venv/bin/python -I scripts/analysis/hand_probes/E077/e077_lambda_describe.py 0.0004
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from gsclab.analysis import fcgs_token as T  # noqa: E402

PAIRS = (("FMpT", "FM"), ("FDpT", "FMpT"), ("FDpT", "FDrpT"), ("FDrpT", "FMpT"), ("FDrpT", "FM"), ("FDpT", "FM"))


def per_scene(ref: dict, arm: dict, key: str, streams) -> tuple[list[float], float]:
    scenes = sorted(set(ref) & set(arm))
    vals = [100.0 * (T.bits(ref[s], key, streams) - T.bits(arm[s], key, streams)) / T.bits(ref[s], key, streams)
            for s in scenes]
    tr = sum(T.bits(ref[s], key, streams) for s in scenes)
    ta = sum(T.bits(arm[s], key, streams) for s in scenes)
    return vals, 100.0 * (tr - ta) / tr


def stats(v: list[float]) -> str:
    n = len(v)
    m = sum(v) / n
    se = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1) / n)
    return f"{m:+.3f} +- {se:.3f} % ({sum(x > 0 for x in v)}/{n})"


def main(lam: str) -> None:
    rs = T.phase2_runs()
    have = {k: v for k, v in rs.items() if k[1] == lam and v is not None}
    print(f"lambda {lam}: runs {sorted((a, s) for a, _, s in have)}")
    for arm, ref in PAIRS:
        print(f"\n{arm} vs {ref}")
        both = {}
        for seed in T.SEEDS:
            a, r = have.get((arm, lam, seed)), have.get((ref, lam, seed))
            if a is None or r is None:
                continue
            for key in ("ideal", "coded"):
                vals, tot = per_scene(r, a, key, T.STREAMS)
                both.setdefault(key, []).append(vals)
                print(f"  seed {seed} {key:5s}: {stats(vals)}; total {tot:+.3f} %")
            print("  seed", seed, "streams (ideal): " + ", ".join(
                f"{s} {sum(per_scene(r, a, 'ideal', (s,))[0]) / len(r):+.3f} %" for s in T.STREAMS))
        if len(both.get("ideal", [])) == 2:
            for key in ("ideal", "coded"):
                mean = [(x + y) / 2 for x, y in zip(*both[key])]
                print(f"  two seeds {key:5s}: {stats(mean)}")
    print("\nseed 1 vs seed 0 per arm (ideal; positive = seed 1 fewer bits)")
    for arm in T.PHASE2_ARMS:
        a0, a1 = have.get((arm, lam, 0)), have.get((arm, lam, 1))
        if a0 is not None and a1 is not None:
            vals, tot = per_scene(a0, a1, "ideal", T.STREAMS)
            print(f"  {arm}: {stats(vals)}; total {tot:+.3f} %")
    print("\nper run: token share (scene mean, %), coded / ideal per stream")
    for (arm, _, seed), r in sorted(have.items()):
        share = sum(sum(v[s]["token_bits"] for s in T.STREAMS) / T.bits(v, "ideal") for v in r.values()) / len(r)
        ratio = {s: sum(v[s]["coded"] for v in r.values()) / sum(v[s]["ideal"] for v in r.values())
                 for s in T.STREAMS} if all(v[s]["coded"] is not None for v in r.values() for s in T.STREAMS) else None
        print(f"  {arm} seed {seed}: token {100 * share:.4f} %, coded/ideal "
              + (", ".join(f"{s} {x:.4f}" for s, x in ratio.items()) if ratio else "-"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "0.0004")
