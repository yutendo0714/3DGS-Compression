"""Descriptive numbers for E085's phase 2 (heldout100e) runs that exist so far (not the verdict: that is
gsclab.analysis.fcgs_scene_memory's block, from the four runs).

    .venv/bin/python -I e085_heldout_describe.py [<phase 2 dir, default outputs/E085/phase2/lmb0.0004>]

Runs: S_seed<s> (variant S) and M_seed<s> (variants M and MS: E084's M, without and with the earlier parts'
candidates). Per run: each variant's ideal bits vs FM (all parts / part 0 / parts 1+), its coder's bits vs its ideal
bits, bits per Gaussian, the share of candidates from earlier parts, time and peak. Checks: every run holds the same
scenes, parts and rows; FM's bits equal between the S and M runs of a seed. With the S and M runs of a seed: S vs M,
MS vs M and S vs MS on the coder's bits (and the ideal bits) per scene. With both seeds of an arm: the seeds
compared (absolute bits of the same rows).
"""
import json
import math
import sys
from pathlib import Path

STREAMS = ("fea", "feq", "geo")
VARIANTS = {"S": ("S",), "M": ("M", "MS")}
SEEDS = (0, 1)
first, later = (lambda k: k == 0), (lambda k: k >= 1)


def stats(v):
    n = len(v)
    m = sum(v) / n
    se = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1) / n) if n > 1 else float("nan")
    loo = min((sum(v) - x) / (n - 1) for x in v) if n > 1 else float("nan")
    return f"{m:+.3f} ± {se:.3f} ({sum(x > 0 for x in v)}/{n}, {min(v):+.3f}..{max(v):+.3f}, LOO min {loo:+.3f})"


def total(parts, key, streams=STREAMS, which=None, stages=None):
    return sum(st[key] for k, rec in parts.items() if which is None or which(int(k))
               for s in streams for g, st in enumerate(rec[s]["stages"]) if stages is None or g in stages)


def saving(base, kb, arm, ka, streams=STREAMS, which=None):
    b = total(base, kb, streams, which)
    return 100.0 * (b - total(arm, ka, streams, which)) / b


def shape(parts):
    return {k: {s: [st["rows"] for st in rec[s]["stages"]] for s in STREAMS} for k, rec in parts.items()}


def describe_run(name, info, scenes, multi):
    sp = info["scenes"]
    g = sum(rec["gaussians"] for sid in scenes for rec in sp[sid].values())
    print(f"\n=== {name} (arm {info['arm']}, seed {info['seed']}, {info['scenes_name']}, coded {info['coded']}) ===")
    print(f"checkpoint {info['checkpoint']}")
    fm = sum(total(sp[sid], "fm") for sid in scenes)
    print(f"FM ideal: {fm / g:.3f} bits per Gaussian")
    for v in VARIANTS[info["arm"]]:
        print(f"\n{v} vs FM (ideal, per scene mean ± SE (positive/n, range, LOO min); total):")
        for label, which, group in (("all parts", None, scenes), ("part 0", first, scenes), ("parts 1+", later, multi)):
            if not group:
                continue
            for streams in (STREAMS,) + tuple((s,) for s in STREAMS):
                vals = [saving(sp[sid], "fm", sp[sid], v, streams, which) for sid in group]
                tf = sum(total(sp[sid], "fm", streams, which) for sid in group)
                tv = sum(total(sp[sid], v, streams, which) for sid in group)
                print(f"  {label:9s} {'+'.join(streams):12s} {stats(vals)} total {100 * (tf - tv) / tf:+.3f}")
        print("  by stage (parts 1+ / part 0), main symbols, totals over scenes:")
        for st in range(4):
            out = []
            for which, group in ((later, multi), (first, scenes)):
                tf = sum(total(sp[sid], "fm", STREAMS, which, {st}) for sid in group)
                tv = sum(total(sp[sid], v, STREAMS, which, {st}) for sid in group)
                out.append(f"{100 * (tf - tv) / tf:+.3f}" if tf else "—")
            print(f"    stage {st}: parts 1+ {out[0]} / part 0 {out[1]}")
        key = f"{v}_coded"
        if info["coded"]:
            ideal = sum(total(sp[sid], v) for sid in scenes)
            coded = sum(total(sp[sid], key) for sid in scenes)
            ratios = " ".join(f"{s} {sum(total(sp[sid], key, (s,)) for sid in scenes) / sum(total(sp[sid], v, (s,)) for sid in scenes):.4f}"
                              for s in STREAMS)
            print(f"  coder: {coded / g:.3f} bits per Gaussian (ideal {ideal / g:.3f}); coded / ideal {coded / ideal:.4f}"
                  f" ({ratios})")
            vals = [100 * (total(sp[sid], key) - total(sp[sid], v)) / total(sp[sid], v) for sid in scenes]
            print(f"  coded over ideal per scene (%): {stats(vals)}")
        bk = f"{v}_bank"
        if multi and bk in sp[multi[0]]["1"]["fea"]["stages"][0]:
            print("  share of candidates from earlier parts (parts 1+, rows-weighted):")
            for s in STREAMS:
                row = []
                for st in range(4):
                    b = sum(rec[s]["stages"][st][bk] for sid in multi for k, rec in sp[sid].items() if int(k) >= 1)
                    r = sum(rec[s]["stages"][st]["rows"] for sid in multi for k, rec in sp[sid].items() if int(k) >= 1)
                    row.append(f"{b / r:.3f}")
                print(f"    {s}: stages 0-3 {' '.join(row)}")
        srch = sum(st.get(f"{v}_search_s", 0) for sid in scenes for rec in sp[sid].values()
                   for s in STREAMS for st in rec[s]["stages"])
        print(f"  candidate search: {srch:,.0f} s")
    secs = sum(rec.get("seconds", 0) for sid in scenes for rec in sp[sid].values())
    peak = max(rec.get("peak_gib", 0) for sid in scenes for rec in sp[sid].values())
    print(f"\nparts' seconds {secs:,.0f} ({secs / 3600:.1f} h); peak {peak} GiB")


def compare(label, base, kb, arm, ka, scenes, multi, single):
    print(f"\n{label} (per scene: 100 (B_{kb} - B_{ka}) / B_{kb}):")
    for streams in (STREAMS,) + tuple((s,) for s in STREAMS):
        for glabel, group, which in (("all", scenes, None), ("2+ parts", multi, None), ("1 part", single, None),
                                     ("parts 1+", multi, later)):
            if not group:
                continue
            vals = [saving(base[sid], kb, arm[sid], ka, streams, which) for sid in group]
            tb = sum(total(base[sid], kb, streams, which) for sid in group)
            ta = sum(total(arm[sid], ka, streams, which) for sid in group)
            print(f"  {'+'.join(streams):12s} {glabel:8s} {stats(vals)} total {100 * (tb - ta) / tb:+.3f}")
    return {sid: saving(base[sid], kb, arm[sid], ka) for sid in scenes}


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/E085/phase2/lmb0.0004")
    runs = {}
    for arm in VARIANTS:
        for seed in SEEDS:
            f = root / f"{arm}_seed{seed}" / "results.json"
            if f.exists():
                runs[(arm, seed)] = json.loads(f.read_text())["fcgs"]
    if not runs:
        print("no phase 2 runs yet")
        return
    print("runs: " + ", ".join(f"{a}_seed{s}" for a, s in runs))
    ref = next(iter(runs.values()))["scenes"]
    scenes = sorted(ref)
    for (arm, seed), info in runs.items():
        assert info["arm"] == arm and info["seed"] == seed, (arm, seed)
        sp = info["scenes"]
        assert sorted(sp) == scenes, f"{arm}_seed{seed}: scene set differs"
        for sid in scenes:
            assert shape(sp[sid]) == shape(ref[sid]), f"{arm}_seed{seed} {sid}: parts or rows differ"
    multi = [sid for sid in scenes if len(ref[sid]) > 1]
    single = [sid for sid in scenes if len(ref[sid]) == 1]
    g = sum(rec["gaussians"] for sid in scenes for rec in ref[sid].values())
    print(f"scenes {len(scenes)}: {len(multi)} with 2+ parts, {len(single)} single-part; "
          f"parts {sum(len(ref[s]) for s in scenes)}; Gaussians {g:,}; every run: same scenes, parts and rows")
    for seed in SEEDS:
        if ("S", seed) in runs and ("M", seed) in runs:
            a, b = runs[("S", seed)]["scenes"], runs[("M", seed)]["scenes"]
            worst = max(abs(total(a[sid], "fm", (s,)) - total(b[sid], "fm", (s,))) / total(b[sid], "fm", (s,))
                        for sid in scenes for s in STREAMS)
            print(f"seed {seed}: FM bits, S run vs M run: max relative difference {worst:.2e}")
    for (arm, seed), info in runs.items():
        describe_run(f"{arm}_seed{seed}", info, scenes, multi)
    per_seed = {}
    for seed in SEEDS:
        if ("S", seed) in runs and ("M", seed) in runs:
            S, M = runs[("S", seed)]["scenes"], runs[("M", seed)]["scenes"]
            print(f"\n=== seed {seed}: S vs M (the same seed) ===")
            per_seed[seed] = {
                "S vs M": compare("S vs M, coded", M, "M_coded", S, "S_coded", scenes, multi, single),
                "MS vs M": compare("MS vs M, coded", M, "M_coded", M, "MS_coded", scenes, multi, single),
                "S vs MS": compare("S vs MS, coded", M, "MS_coded", S, "S_coded", scenes, multi, single)}
            compare("S vs M, ideal", M, "M", S, "S", scenes, multi, single)
            compare("MS vs M, ideal", M, "M", M, "MS", scenes, multi, single)
    if len(per_seed) == 2:
        print("\n=== the two seeds averaged per scene (coded; the note's s_i; the verdict is the analysis block's) ===")
        for label in ("S vs M", "MS vs M", "S vs MS"):
            vals = [(per_seed[0][label][sid] + per_seed[1][label][sid]) / 2 for sid in scenes]
            means = " / ".join(f"{sum(per_seed[s][label].values()) / len(scenes):+.3f}" for s in SEEDS)
            print(f"  {label:8s} {stats(vals)}; seed means {means}")
    for arm in VARIANTS:
        if (arm, 0) in runs and (arm, 1) in runs:
            a, b = runs[(arm, 1)]["scenes"], runs[(arm, 0)]["scenes"]
            print(f"\n=== {arm}: seed 1 vs seed 0 (positive = seed 1 fewer bits; rows equal) ===")
            keys = [(v, v) for v in VARIANTS[arm]] + [("fm", "fm")]
            keys += [(f"{v}_coded", f"{v}_coded") for v in VARIANTS[arm] if runs[(arm, 0)]["coded"]]
            for kb, ka in keys:
                vals = [saving(b[sid], kb, a[sid], ka) for sid in scenes]
                tb = sum(total(b[sid], kb) for sid in scenes)
                ta = sum(total(a[sid], ka) for sid in scenes)
                print(f"  {kb:9s} {stats(vals)} total {100 * (tb - ta) / tb:+.3f}")


if __name__ == "__main__":
    main()
