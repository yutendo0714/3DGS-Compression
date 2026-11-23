"""Descriptive: how the anchor latent's channels are used by two seeds of the same arm, and how the feature and
latent streams move with it, over finished pairs of runs <name>_seed0 / <name>_seed1 below an experiment folder
(e.g. E013: drjohnson, garden, room x 3 rates x O0, O1, O3). Context for E033's table (gsclab.analysis.latent_use)
and for reading two-seed BD-rates (E039, E043).

    python -m gsclab.analysis.latent_seeds E013
"""
import json
import sys

from ..paths import OUTPUTS
from . import latent_use


def pairs(exp: str) -> list[dict]:
    rows = []
    for one in sorted(OUTPUTS.joinpath(exp).glob("*/*/*_seed1")):
        zero = one.with_name(one.name[: -len("_seed1")] + "_seed0")
        if not all((d / "results.json").exists() and (d / "ledger.json").exists() for d in (zero, one)):
            continue
        c0, c1 = latent_use.channels(zero), latent_use.channels(one)
        l0, l1 = (json.loads((d / "ledger.json").read_text()) for d in (zero, one))
        r0, r1 = (next(iter(json.loads((d / "results.json").read_text()).values())) for d in (zero, one))
        rows.append({"scene": one.parent.name, "run": one.name[: -len("_seed1")], "c0": c0, "c1": c1,
                     "active": latent_use.collapsed(c0) - latent_use.collapsed(c1),
                     "feat_kb": (l1["feat"] - l0["feat"]) / 1000, "latent_kb": (sum(c1) - sum(c0)) / 1000,
                     "size_pct": 100 * (l1["total"] / l0["total"] - 1), "psnr": r1["PSNR"] - r0["PSNR"]})
    return rows


def main(argv=None):
    exp = (argv or sys.argv[1:] or ["E013"])[0]
    rows = pairs(exp)
    print("| シーン | run | seed 0のlatent（KB） | seed 1 | 使われるchの差 s1 − s0 | 特徴 s1 − s0（KB） | latent（KB） | サイズ | ΔPSNR |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['scene']} | {r['run']} | {latent_use.kb(r['c0'])} | {latent_use.kb(r['c1'])} | {r['active']:+d} | "
              f"{r['feat_kb']:+.1f} | {r['latent_kb']:+.1f} | {r['size_pct']:+.2f}% | {r['psnr']:+.3f} |")
    for k in sorted({r["active"] for r in rows}):
        group = [r for r in rows if r["active"] == k]
        mean = lambda key: sum(r[key] for r in group) / len(group)
        print(f"\nused channels {k:+d}: {len(group)} pairs, feature {mean('feat_kb'):+.1f} KB, latent {mean('latent_kb'):+.1f} KB, "
              f"size {mean('size_pct'):+.2f}%, PSNR {mean('psnr'):+.3f} dB (means)")


if __name__ == "__main__":
    main()
