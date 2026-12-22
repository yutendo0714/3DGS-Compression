"""Descriptive numbers for one E085 S run on dev (not a verdict): S vs FM by part / stream / stage, S vs E084's M
(scene totals per stream, the same seed), the share of candidates from earlier parts, time.

    .venv/bin/python e085_s_describe.py <S results dir> <E084 M results dir> [<S results dir of the other seed>]

Pass "-" for the M dir when E084's run of that seed has not finished: the FM check, S vs M and M's parameter count are
then skipped. With a third directory, S is also compared with the other seed's S and the FMs of the two seeds (absolute
ideal bits of the same rows, per scene).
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
    s_dir = Path(sys.argv[1])
    m_dir = None if sys.argv[2] == "-" else Path(sys.argv[2])
    S = json.loads((s_dir / "results.json").read_text())["fcgs"]
    M = json.loads((m_dir / "results.json").read_text())["fcgs"] if m_dir else None
    sp = S.get("dev") or S["scenes"]
    md = M["dev"] if M else None
    scenes = sorted(set(sp) & set(md)) if md else sorted(sp)
    if md and (scenes != sorted(sp) or scenes != sorted(md)):
        print(f"WARNING: scene sets differ: S {len(sp)}, M {len(md)}, common {len(scenes)}")
    # 1. FM bits and rows equal to E084's evaluation of the same rows
    if md:
        worst = 0.0
        for sid in scenes:
            for s in STREAMS:
                fm_s = total(sp[sid], "fm", (s,))
                worst = max(worst, abs(fm_s - md[sid][s]["fm"]) / md[sid][s]["fm"])
                rows_s = sum(rec[s]["rows"] for rec in sp[sid].values())
                assert rows_s == md[sid][s]["rows"], (sid, s, rows_s, md[sid][s]["rows"])
        print(f"FM bits vs E084's: max relative difference {worst:.2e}; rows equal")
    else:
        print("no E084 M run given: FM check and S vs M skipped")
    multi = [sid for sid in scenes if len(sp[sid]) > 1]
    single = [sid for sid in scenes if len(sp[sid]) == 1]
    print(f"scenes {len(scenes)}: {len(multi)} with 2+ parts, {len(single)} single-part; "
          f"parts {sum(len(sp[s]) for s in scenes)}")
    first, later = (lambda k: k == 0), (lambda k: k >= 1)
    # 2. S vs FM
    print("\nS vs FM (ideal, per scene mean ± SE (positive/n, range); total):")
    for label, which, group in (("all parts", None, scenes), ("part 0", first, scenes), ("parts 1+", later, multi)):
        for streams in (STREAMS,) + tuple((s,) for s in STREAMS):
            v = [100 * (total(sp[sid], "fm", streams, which) - total(sp[sid], "S", streams, which))
                 / total(sp[sid], "fm", streams, which) for sid in group]
            tf = sum(total(sp[sid], "fm", streams, which) for sid in group)
            ts = sum(total(sp[sid], "S", streams, which) for sid in group)
            print(f"  {label:9s} {'+'.join(streams):12s} {stats(v)} total {100 * (tf - ts) / tf:+.3f}")
    print("  by stage (parts 1+ / part 0), main symbols, totals over scenes:")
    for g in range(4):
        out = []
        for which, group in ((later, multi), (first, scenes)):
            tf = sum(total(sp[sid], "fm", STREAMS, which, {g}) for sid in group)
            ts = sum(total(sp[sid], "S", STREAMS, which, {g}) for sid in group)
            out.append(f"{100 * (tf - ts) / tf:+.3f}")
        print(f"    stage {g}: parts 1+ {out[0]} / part 0 {out[1]}")
    # 3. S vs M (E084's run: scene totals per stream)
    if md:
        print("\nS vs M (E084, same seed; scene totals, ideal):")
        for streams in (STREAMS,) + tuple((s,) for s in STREAMS):
            for label, group in (("all", scenes), ("2+ parts", multi), ("1 part", single)):
                if not group:
                    continue
                v = [100 * (sum(md[sid][s]["ideal"] for s in streams) - total(sp[sid], "S", streams))
                     / sum(md[sid][s]["ideal"] for s in streams) for sid in group]
                tm = sum(md[sid][s]["ideal"] for sid in group for s in streams)
                ts = sum(total(sp[sid], "S", streams) for sid in group)
                print(f"  {'+'.join(streams):12s} {label:8s} {stats(v)} total {100 * (tm - ts) / tm:+.3f}")
        vm = [100 * (sum(md[sid][s]["fm"] - md[sid][s]["ideal"] for s in STREAMS)) / sum(md[sid][s]["fm"] for s in STREAMS)
              for sid in scenes]
        print(f"  (M vs FM, all: {stats(vm)})")
    # 4. candidates from earlier parts (parts 1+)
    print("\nshare of candidates from earlier parts (parts 1+, rows-weighted):")
    for s in STREAMS:
        row = []
        for g in range(4):
            b = sum(rec[s]["stages"][g]["S_bank"] for sid in multi for k, rec in sp[sid].items() if int(k) >= 1)
            r = sum(rec[s]["stages"][g]["rows"] for sid in multi for k, rec in sp[sid].items() if int(k) >= 1)
            row.append(f"{b / r:.3f}")
        print(f"  {s}: stages 0-3 {' '.join(row)}")
    srch = sum(rec[s]["stages"][g].get("S_search_s", 0) for sid in scenes for rec in sp[sid].values()
               for s in STREAMS for g in range(4))
    print(f"\ncandidate search (all parts, streams): {srch:,.0f} s")
    ts = S.get("train_seconds") or 0
    hp = sum(S.get("head_parameters", {}).values())
    mp = f" (M {sum(M['head_parameters'].values()):,})" if M else ""
    print(f"train_seconds {ts:,} ({ts / 3600:.1f} h); head parameters "
          f"{hp:,}{mp}; "
          f"peak {max(rec.get('peak_gib', 0) for sid in scenes for rec in sp[sid].values())} GiB")
    # 5. the other seed's S (absolute ideal bits of the same rows; the FMs of the two seeds differ)
    if len(sys.argv) > 3:
        S2 = json.loads((Path(sys.argv[3]) / "results.json").read_text())["fcgs"]
        sp2 = S2.get("dev") or S2["scenes"]
        assert sorted(sp2) == sorted(sp), "scene sets differ between the seeds"
        for sid in scenes:
            assert sorted(sp2[sid]) == sorted(sp[sid]), sid
            for s in STREAMS:
                assert [rec[s]["rows"] for _, rec in sorted(sp2[sid].items())] == \
                    [rec[s]["rows"] for _, rec in sorted(sp[sid].items())], (sid, s)
        print(f"\nthis seed ({S.get('seed')}) vs the other seed ({S2.get('seed')}); rows equal; "
              f"positive = this seed fewer bits:")
        for key, name in (("S", "S"), ("fm", "FM")):
            for streams in (STREAMS,) + tuple((s,) for s in STREAMS):
                for label, group in (("all", scenes), ("2+ parts", multi), ("1 part", single)):
                    if not group:
                        continue
                    v = [100 * (total(sp2[sid], key, streams) - total(sp[sid], key, streams))
                         / total(sp2[sid], key, streams) for sid in group]
                    t2 = sum(total(sp2[sid], key, streams) for sid in group)
                    t1 = sum(total(sp[sid], key, streams) for sid in group)
                    print(f"  {name:2s} {'+'.join(streams):12s} {label:8s} {stats(v)} total {100 * (t2 - t1) / t2:+.3f}")
        print("  saving vs FM, this seed minus the other seed (percentage points, per scene):")
        for label, which, group in (("all parts", None, scenes), ("part 0", first, scenes), ("parts 1+", later, multi)):
            v = []
            for sid in group:
                a = [100 * (total(x[sid], "fm", STREAMS, which) - total(x[sid], "S", STREAMS, which))
                     / total(x[sid], "fm", STREAMS, which) for x in (sp, sp2)]
                v.append(a[0] - a[1])
            print(f"    {label:9s} {stats(v)}")


if __name__ == "__main__":
    main()
