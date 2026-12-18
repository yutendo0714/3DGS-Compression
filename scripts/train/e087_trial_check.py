"""E087's trial check (docs/experiments/E087_fcgs_window_memory.md): the hand trial's three steps in outputs/E087/_trial
(W: arm W trained 300 steps at full size; eval: dev's first scene, every part, coded, E086's plan, with the references;
decode: the codec's check of W with the plan on dev's first multi-part scene, its first 2 parts' first 200,000 rows).
Exit 0 when every check holds:

  1. M (E084's M seed 0, 20,000 steps, read by gsclab.fcgs_window_memory) and FM equal E084's final evaluation of
     that scene, per stream (the ideal bits);
  2. MW (the window read by M's head) and MWP equal E084's hand probe 5's W and WP on that scene, per part and stream
     (scripts/analysis/hand_probes/E084/e084_window_probe_M_seed0.json);
  3. S (E085's trial head) equals E085's trial evaluation (ideal and coder's bits, per part, stream and stage);
  4. MP and M's and MP's coder's bits equal E086's trial (the same head, scene and plan);
  5. fea, which the plan keeps as the mixture, holds <v>P = <v> for every variant; per stream, W's and WP's coder's
     bits over their ideal bits are within 1 % of M's and MP's ratios on the same scene (the coder's overhead is the
     same for every arm: about 0.4 % on feq, 0.2-0.3 % on geo, and about 10 % on fea, whose symbols average about
     0.06 bits while the coder writes about 6 bytes per chunk of 10,000 symbols: E086's note);
  6. the decode check holds (symbols, spatial context, memory features, the bank's positions, colours);
  7. W's head has 256 more parameters per stream than E085's S head.

    python scripts/train/e087_trial_check.py outputs/E087/_trial
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STREAMS = ("fea", "feq", "geo")
E084 = ROOT / "outputs/E084/phase1/lmb0.0004/M_seed0/results.json"
E085_EVAL = ROOT / "outputs/E085/_trial/eval_S/results.json"
E085_S = ROOT / "outputs/E085/_trial/S/results.json"
E086 = ROOT / "outputs/E086/_trial/eval/results.json"
PROBE5 = ROOT / "scripts/analysis/hand_probes/E084/e084_window_probe_M_seed0.json"
TOL = 1e-6


def fcgs(path: Path) -> dict:
    return json.loads(path.read_text())["fcgs"]


def rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b) if b else abs(a)


def stage_sum(rec: dict, s: str, key: str) -> float:
    return sum(st[key] for st in rec[s]["stages"])


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    trial = Path(argv[0])
    failures, worst = [], {}

    def check(name: str, a: float, b: float, tol: float = TOL) -> None:
        r = rel(a, b)
        worst[name] = max(worst.get(name, 0.0), r)
        if r > tol:
            failures.append(f"{name}: {a} vs {b} (relative {r:.1e})")

    train = fcgs(trial / "W" / "results.json")
    ev = fcgs(trial / "eval" / "results.json")
    (sid, parts), = ev["scenes"].items()
    names = set(ev["variants"])
    assert names == {"W", "M", "MW", "S"}, ev["variants"]
    # 1. M and FM against E084's final evaluation (whole scene, per stream)
    ref = fcgs(E084)["dev"][sid]
    for s in STREAMS:
        check("M = E084", sum(stage_sum(rec, s, "M") for rec in parts.values()), ref[s]["ideal"])
        check("FM = E084", sum(stage_sum(rec, s, "fm") for rec in parts.values()), ref[s]["fm"])
    # 2. MW and MWP against probe 5's W and WP (per part and stream)
    probe = json.loads(PROBE5.read_text())["scenes"][sid]
    assert len(probe) == len(parts), (len(probe), len(parts))
    for k, rec in parts.items():
        for s in STREAMS:
            for mine, theirs in (("MW", "W"), ("MWP", "WP"), ("M", "M"), ("MP", "MP")):
                check(f"{mine} = probe 5's {theirs}", stage_sum(rec, s, mine), sum(st[theirs] for st in probe[int(k)][s]))
    # 3. S against E085's trial evaluation (per part, stream and stage; the coder's bits exactly)
    e085 = fcgs(E085_EVAL)["scenes"][sid]
    for k, rec in parts.items():
        for s in STREAMS:
            for st, st85 in zip(rec[s]["stages"], e085[k][s]["stages"]):
                check("S = E085's trial", st["S"], st85["S"])
                if st["S_coded"] != st85["S_coded"]:
                    failures.append(f"S_coded part {k} {s}: {st['S_coded']} vs {st85['S_coded']}")
    # 4. MP and the coder's bits against E086's trial (whole scene, per stream)
    e086 = fcgs(E086)["scenes"][sid]
    for s in STREAMS:
        check("MP = E086's trial", sum(stage_sum(rec, s, "MP") for rec in parts.values()), e086[s]["ideal"])
        for mine, theirs in (("MP_coded", "coded"), ("M_coded", "coded_m")):
            a = sum(stage_sum(rec, s, mine) for rec in parts.values())
            if a != e086[s][theirs]:
                failures.append(f"{mine} {s}: {a} vs E086's {theirs} {e086[s][theirs]}")
    # 5. fea keeps the mixture; the coder's overhead
    ratio = {}
    for rec in parts.values():
        for st in rec["fea"]["stages"]:
            for v in names:
                if st[f"{v}P"] != st[v] or st[f"{v}P_coded"] != st[f"{v}_coded"]:
                    failures.append(f"fea {v}P differs from {v}")
    for v in ("M", "MP", "W", "WP"):
        for s in STREAMS:
            ideal = sum(stage_sum(rec, s, v) for rec in parts.values())
            coded = sum(stage_sum(rec, s, f"{v}_coded") for rec in parts.values())
            ratio[f"{v}/{s}"] = coded / ideal
    for v, ref in (("W", "M"), ("WP", "MP")):
        for s in STREAMS:
            r, r_ref = ratio[f"{v}/{s}"], ratio[f"{ref}/{s}"]
            if not (r >= 1.0 and abs(r / r_ref - 1) < 0.01):
                failures.append(f"{v} {s}: coder / ideal {ratio[f'{v}/{s}']:.5f} vs {ref}'s {ratio[f'{ref}/{s}']:.5f}")
    # 6. the decode check
    dec = fcgs(trial / "decode" / "results.json")
    if not dec["all_equal"]:
        failures.append("the decode check does not hold")
    # 7. the head's size
    s_heads = fcgs(E085_S)["head_parameters"]
    for s in STREAMS:
        if train["head_parameters"][s] - s_heads[s] != 256:
            failures.append(f"{s} head: {train['head_parameters'][s]} vs S {s_heads[s]}")
    totals = {v: sum(stage_sum(rec, s, v) for rec in parts.values() for s in STREAMS)
              for v in ("fm", "M", "MP", "MW", "MWP", "S", "SP", "W", "WP")}
    print(f"trial {sid[:12]} ({len(parts)} parts): " + ", ".join(
        f"{v} {100 * (totals['fm'] - t) / totals['fm']:+.3f} %" for v, t in totals.items() if v != "fm") + " vs FM")
    print("worst relative differences: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    print("coder / ideal: " + ", ".join(f"{k} {v:.5f}" for k, v in ratio.items()))
    print(f"W trained {train.get('train_seconds')} s for 300 steps; head parameters {train['head_parameters']}; "
          f"decode check rows {dec.get('rows')}: {dec['all_equal']}")
    for f in failures:
        print("FAILED:", f)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
