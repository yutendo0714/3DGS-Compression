"""E085 phase 2, descriptive (the verdict is the block's): does the saving from earlier parts grow with the window?

One run that holds M and MS on the same rows (the M run on heldout100e). For every part k >= 1 of a scene with 2+
parts, MS differs from M only in the candidate set: MS adds the earlier parts' rows (the bank, `bank_rows` per stream)
to the part's own earlier stages. This groups parts by k (the number of earlier parts) and by the bank's size over
the part's rows, and pairs parts 1 and 2 within the scenes that have 3+ parts.

    s_k = 100 (B_M - B_MS) / B_M of part k (ideal bits, fea+feq+geo, all four stages; coded bits where recorded)
    bank share = the rows-weighted share of MS's candidates that came from the bank (`MS_bank` / rows)

    .venv/bin/python -I scripts/analysis/hand_probes/E085/e085_window_describe.py outputs/E085/phase2/lmb0.0004/M_seed0
"""
import json
import math
import sys
from pathlib import Path

STREAMS = ("fea", "feq", "geo")


def total(rec: dict, key: str, streams=STREAMS) -> float:
    return sum(st[key] for s in streams for st in rec[s]["stages"])


def stats(v: list[float]) -> str:
    n = len(v)
    if n < 2:
        return f"{v[0]:+.3f} (n=1)" if v else "—"
    m = sum(v) / n
    se = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1) / n)
    return f"{m:+.3f} +- {se:.3f} % ({sum(x > 0 for x in v)}/{n})"


def spearman(x: list[float], y: list[float]) -> float:
    def ranks(a):
        order = sorted(range(len(a)), key=lambda i: a[i])
        r = [0.0] * len(a)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and a[order[j + 1]] == a[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return cov / math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))


def main(run: str) -> None:
    sc = json.loads((Path(run) / "results.json").read_text())["fcgs"]["scenes"]
    coded = "M_coded" in sc[next(iter(sc))]["0"]["fea"]["stages"][0]
    parts = []                                  # (scene, k, n_parts, rows, bank_rows, s_ideal, s_coded, share, per stream)
    for sid, rec in sc.items():
        n = len(rec)
        for k, p in rec.items():
            k = int(k)
            if k == 0:
                continue
            rows = sum(p[s]["rows"] for s in STREAMS)
            bank = sum(p[s]["bank_rows"] for s in STREAMS)
            m, ms = total(p, "M"), total(p, "MS")
            sc_c = (100 * (total(p, "M_coded") - total(p, "MS_coded")) / total(p, "M_coded")) if coded else None
            share = sum(st["MS_bank"] for s in STREAMS for st in p[s]["stages"]) / rows
            per = {s: 100 * (total(p, "M", (s,)) - total(p, "MS", (s,))) / total(p, "M", (s,)) for s in STREAMS}
            fm = total(p, "fm")
            parts.append(dict(sid=sid, k=k, n=n, rows=rows, bank=bank, s=100 * (m - ms) / m, sc=sc_c, share=share,
                              per=per, last=(k == n - 1), m=m, ms=ms, gauss=p["gaussians"], fm=fm,
                              s_m=100 * (fm - m) / fm))
    first = {sid: rec["0"] for sid, rec in sc.items() if len(rec) >= 2}      # part 0 of the scenes with 2+ parts
    print(f"run {run}: {len(sc)} scenes, {sum(len(r) for r in sc.values())} parts; parts k >= 1: {len(parts)}"
          f" (in {len({p['sid'] for p in parts})} scenes); coded {coded}")
    hist = {}
    for p in parts:
        hist[p["n"]] = hist.get(p["n"], 0) + 1
    print("parts k >= 1 by the scene's number of parts:", dict(sorted(hist.items())))

    print("\nby k (the number of earlier parts); per part mean +- SE, and totals over the parts (MS vs M, ideal):")
    groups = [("k = 1", lambda p: p["k"] == 1), ("k = 2", lambda p: p["k"] == 2), ("k = 3", lambda p: p["k"] == 3),
              ("k >= 4", lambda p: p["k"] >= 4)]
    for label, f in groups:
        g = [p for p in parts if f(p)]
        if not g:
            continue
        tm, tms = sum(p["m"] for p in g), sum(p["ms"] for p in g)
        line = (f"  {label:7s} n {len(g):3d}: s {stats([p['s'] for p in g])}; total {100 * (tm - tms) / tm:+.3f} %;"
                f" bank / rows median {sorted(p['bank'] / p['rows'] for p in g)[len(g) // 2]:.2f};"
                f" bank share {sum(p['share'] * p['rows'] for p in g) / sum(p['rows'] for p in g):.3f};"
                f" last parts {sum(p['last'] for p in g)}")
        if coded:
            line += f"; coded s {stats([p['sc'] for p in g])}"
        print(line)
        print("           streams (per part mean): " + ", ".join(
            f"{s} {sum(p['per'][s] for p in g) / len(g):+.3f} %" for s in STREAMS))

    print("\nwithin the scenes with 3+ parts, part 2 vs part 1 (paired; s_2 - s_1, ideal):")
    pairs = []
    by = {}
    for p in parts:
        by.setdefault(p["sid"], {})[p["k"]] = p
    for sid, d in by.items():
        if 1 in d and 2 in d:
            pairs.append((d[1], d[2]))
    if pairs:
        diff = [b["s"] - a["s"] for a, b in pairs]
        print(f"  {len(pairs)} scenes: s_2 - s_1 {stats(diff)}; part 2 is the last part in {sum(b['last'] for _, b in pairs)}")
        full = [(a, b) for a, b in pairs if not b["last"]]
        if full:
            d2 = [b["s"] - a["s"] for a, b in full]
            print(f"  part 2 not the last (both full-size parts): {len(full)} scenes, s_2 - s_1 {stats(d2)}")
        print("  bank share part 1 -> part 2 (rows-weighted): "
              f"{sum(a['share'] * a['rows'] for a, _ in pairs) / sum(a['rows'] for a, _ in pairs):.3f} -> "
              f"{sum(b['share'] * b['rows'] for _, b in pairs) / sum(b['rows'] for _, b in pairs):.3f}")

    print("\nacross all parts k >= 1, rank correlation (Spearman) of s with:")
    s = [p["s"] for p in parts]
    for label, x in (("k", [p["k"] for p in parts]), ("bank / rows", [p["bank"] / p["rows"] for p in parts]),
                     ("bank share", [p["share"] for p in parts]), ("rows", [p["rows"] for p in parts]),
                     ("last part (0/1)", [float(p["last"]) for p in parts])):
        print(f"  {label:15s} {spearman(x, s):+.3f}")
    print("\nfull-size parts only (not the scene's last part; their rows are comparable):")
    full = [p for p in parts if not p["last"]]
    for label, f in groups:
        g = [p for p in full if f(p)]
        if g:
            tm, tms = sum(p["m"] for p in g), sum(p["ms"] for p in g)
            print(f"  {label:7s} n {len(g):3d}: s {stats([p['s'] for p in g])}; total {100 * (tm - tms) / tm:+.3f} %;"
                  f" rows median {sorted(p['rows'] for p in g)[len(g) // 2]:,};"
                  f" bank share {sum(p['share'] * p['rows'] for p in g) / sum(p['rows'] for p in g):.3f}")
    print("\nare later parts different without the bank? full-size parts (and part 0 of the scenes with 2+ parts):"
          " FM bits per Gaussian, M vs FM (100 (B_FM - B_M) / B_FM, the part's own earlier stages), MS vs M")
    p0 = [r for r in first.values() if r["gaussians"] == max(x["gaussians"] for x in first.values())]
    fm0 = [total(r, "fm") / r["gaussians"] for r in p0]
    sm0 = [100 * (total(r, "fm") - total(r, "M")) / total(r, "fm") for r in p0]
    print(f"  k = 0   n {len(p0):3d}: FM {sum(fm0) / len(fm0):.3f} bits/G; M vs FM {stats(sm0)}; MS vs M 0 (no bank)")
    for label, f in groups:
        g = [p for p in full if f(p)]
        if g:
            print(f"  {label:7s} n {len(g):3d}: FM {sum(p['fm'] / p['gauss'] for p in g) / len(g):.3f} bits/G;"
                  f" M vs FM {stats([p['s_m'] for p in g])}; MS vs M {stats([p['s'] for p in g])}")

    print("\nscenes with 5+ parts, s_k by k (ideal %; * = the last part) and bank share:")
    for sid, d in sorted(by.items(), key=lambda t: -len(t[1])):
        if len(d) + 1 < 5:
            continue
        print(f"  {sid[:12]} ({len(d) + 1} parts): " + " ".join(
            f"{d[k]['s']:+.2f}{'*' if d[k]['last'] else ''}" for k in sorted(d)))
        print(f"  {'':12s}  bank share: " + " ".join(f"{d[k]['share']:.3f}" for k in sorted(d)))
    if len(full) > 2:
        s = [p["s"] for p in full]
        for label, x in (("k", [p["k"] for p in full]), ("bank / rows", [p["bank"] / p["rows"] for p in full]),
                         ("bank share", [p["share"] for p in full])):
            print(f"  {label:15s} {spearman(x, s):+.3f} (n {len(full)})")


if __name__ == "__main__":
    main(sys.argv[1])
