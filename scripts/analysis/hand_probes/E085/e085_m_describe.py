"""Descriptive numbers for E085's evaluation of E084's M on dev (variants M and MS, one seed) beside E085's S of the
same seed (not a verdict; phase 1 is descriptive and the verdicts are read on heldout100e with two seeds):

  1. checks: the same scenes, parts and rows as S; FM's bits equal to S's run (the same FM, the same rows); M's scene
     totals per stream equal to E084's final evaluation of the same checkpoint (when its dir is given); MS's share of
     candidates from earlier parts equal to S's (the candidates depend on the decoded positions only);
  2. per scene savings (main symbols' ideal bits, all parts / part 0 / parts 1+, by stream): M, MS, S vs FM; MS vs M;
     S vs M; S vs MS;
  3. by stage (totals over scenes): parts 1+ and part 0;
  4. scenes with one part and with two or more;
  5. the candidate search's seconds (M, MS; S's run beside them).

    .venv/bin/python -I e085_m_describe.py <E085 M dev results dir> <E085 S results dir, same seed> [<E084 M dir>]
"""
import json
import math
import sys
from pathlib import Path

STREAMS = ("fea", "feq", "geo")


def stats(v):
    n = len(v)
    m = sum(v) / n
    se = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1) / n) if n > 1 else float("nan")
    return f"{m:+.3f} ± {se:.3f} ({sum(x > 0 for x in v)}/{n}, {min(v):+.3f}..{max(v):+.3f})"


def total(parts, key, streams=STREAMS, which=None, stages=None):
    return sum(st[key] for k, rec in parts.items() if which is None or which(int(k))
               for s in streams for g, st in enumerate(rec[s]["stages"]) if stages is None or g in stages)


def main():
    m_dir, s_dir = Path(sys.argv[1]), Path(sys.argv[2])
    e084_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    M = json.loads((m_dir / "results.json").read_text())["fcgs"]
    S = json.loads((s_dir / "results.json").read_text())["fcgs"]
    assert M.get("seed") == S.get("seed"), (M.get("seed"), S.get("seed"))
    mp = M.get("scenes") or M["dev"]
    sp = S.get("dev") or S["scenes"]
    assert sorted(mp) == sorted(sp), "scene sets differ"
    scenes = sorted(mp)
    # 1. checks
    worst_fm = 0.0
    for sid in scenes:
        assert sorted(mp[sid]) == sorted(sp[sid]), sid
        for k in mp[sid]:
            for s in STREAMS:
                assert mp[sid][k][s]["rows"] == sp[sid][k][s]["rows"], (sid, k, s)
                assert mp[sid][k][s]["bank_rows"] == sp[sid][k][s]["bank_rows"], (sid, k, s)
                for a, b in zip(mp[sid][k][s]["stages"], sp[sid][k][s]["stages"]):
                    assert a["rows"] == b["rows"], (sid, k, s)
                    if b["fm"] > 0:
                        worst_fm = max(worst_fm, abs(a["fm"] - b["fm"]) / b["fm"])
                    assert abs(a.get("MS_bank", 0.0) - b.get("S_bank", 0.0)) <= 1e-6 * max(1.0, b.get("S_bank", 0.0)), \
                        (sid, k, s, a.get("MS_bank"), b.get("S_bank"))
    print(f"seed {M.get('seed')}; checkpoint {M.get('checkpoint')}")
    print(f"FM bits vs S's run: max relative difference {worst_fm:.2e}; rows, bank rows and MS's candidate shares "
          f"equal to S's")
    if e084_dir:
        E = json.loads((e084_dir / "results.json").read_text())["fcgs"]["dev"]
        assert sorted(E) == scenes, "E084's scene set differs"
        worst_m = worst_f = 0.0
        for sid in scenes:
            for s in STREAMS:
                worst_m = max(worst_m, abs(total(mp[sid], "M", (s,)) - E[sid][s]["ideal"]) / E[sid][s]["ideal"])
                worst_f = max(worst_f, abs(total(mp[sid], "fm", (s,)) - E[sid][s]["fm"]) / E[sid][s]["fm"])
        print(f"vs E084's final evaluation ({e084_dir.name}): M max relative difference {worst_m:.2e}, "
              f"FM {worst_f:.2e}")
    multi = [sid for sid in scenes if len(mp[sid]) > 1]
    single = [sid for sid in scenes if len(mp[sid]) == 1]
    print(f"scenes {len(scenes)}: {len(multi)} with 2+ parts, {len(single)} single-part; "
          f"parts {sum(len(mp[s]) for s in scenes)}")
    first, later = (lambda k: k == 0), (lambda k: k >= 1)
    src = {"fm": mp, "M": mp, "MS": mp, "S": sp}
    # 2. per scene savings
    pairs = (("M vs FM", "fm", "M"), ("MS vs FM", "fm", "MS"), ("S vs FM", "fm", "S"), ("MS vs M", "M", "MS"),
             ("S vs M", "M", "S"), ("S vs MS", "MS", "S"))
    print("\nper scene saving 100 (B_base - B_arm) / B_base (ideal; mean ± SE (positive/n, range); total):")
    for label, kb, ka in pairs:
        print(f"  {label}:")
        for part_label, which, group in (("all parts", None, scenes), ("part 0", first, scenes),
                                         ("parts 1+", later, multi)):
            for streams in (STREAMS,) + tuple((s,) for s in STREAMS):
                v = [100 * (total(src[kb][sid], kb, streams, which) - total(src[ka][sid], ka, streams, which))
                     / total(src[kb][sid], kb, streams, which) for sid in group]
                tb = sum(total(src[kb][sid], kb, streams, which) for sid in group)
                ta = sum(total(src[ka][sid], ka, streams, which) for sid in group)
                print(f"    {part_label:9s} {'+'.join(streams):12s} {stats(v)} total {100 * (tb - ta) / tb:+.3f}")
    # 3. by stage
    print("\nby stage, main symbols, totals over scenes (parts 1+ / part 0):")
    for label, kb, ka in pairs:
        out = []
        for g in range(4):
            cells = []
            for which, group in ((later, multi), (first, scenes)):
                tb = sum(total(src[kb][sid], kb, STREAMS, which, {g}) for sid in group)
                ta = sum(total(src[ka][sid], ka, STREAMS, which, {g}) for sid in group)
                cells.append(f"{100 * (tb - ta) / tb:+.3f}" if tb > 0 else "—")
            out.append(f"stage {g} {cells[0]} / {cells[1]}")
        print(f"  {label:9s} " + "; ".join(out))
    # 4. one part vs two or more (all parts)
    print("\nscenes with one part / with two or more (main symbols, all parts):")
    for label, kb, ka in pairs:
        cells = []
        for group in (single, multi):
            v = [100 * (total(src[kb][sid], kb) - total(src[ka][sid], ka)) / total(src[kb][sid], kb) for sid in group]
            cells.append(stats(v) if v else "—")
        print(f"  {label:9s} 1 part {cells[0]}; 2+ parts {cells[1]}")
    # 5. the candidate search
    def search(parts_by_scene, key, which=None):
        return sum(st.get(key, 0.0) for sid in scenes for k, rec in parts_by_scene[sid].items()
                   if which is None or which(int(k)) for s in STREAMS for st in rec[s]["stages"])
    print("\ncandidate search seconds (all parts / parts 1+):")
    for name, parts_by_scene, key in (("M", mp, "M_search_s"), ("MS", mp, "MS_search_s"), ("S", sp, "S_search_s")):
        print(f"  {name:2s} {search(parts_by_scene, key):,.0f} / {search(parts_by_scene, key, later):,.0f}")
    peak = max(rec.get("peak_gib", 0) for sid in scenes for rec in mp[sid].values())
    secs = sum(rec.get("seconds", 0) for sid in scenes for rec in mp[sid].values())
    print(f"evaluation: {secs:,.0f} s over the parts; peak {peak} GiB")


if __name__ == "__main__":
    main()
