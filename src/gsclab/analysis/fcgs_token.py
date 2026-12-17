"""E077 (docs/experiments/E077_fcgs_part_token.md): phase 1's block (dev, lambda 4e-4). Per dev scene, B = the main
symbols' ideal bits (fea + feq + geo, every part) plus the tokens' bits (0 without tokens); an arm's saving against
a reference arm s_i = 100 (B_ref - B_arm) / B_ref, mean +- SE over the 20 scenes. The no-token arms (FM, FD, FDr)
are E069's training runs' dev results; FMt is E077's training run's final dev evaluation; the post-hoc arms (FMpT,
FDpT, FDrpT) are E077's dev evaluations of E069's checkpoints.
The note's phase-1 reading (fixed before any run):
  A  FMt vs FM (seed 0): mean >= 0.5 % and > 2 SE;
  B  FMt vs FMpT (seed 0): mean >= 0.25 %;
  P  FMpT vs FM (the mean over seeds 0 and 1 of each scene's saving): mean >= 0.5 % and > 2 SE;
  A and B -> phase 2 with trained tokens; otherwise P -> phase 2 with post-hoc tokens; otherwise no phase 2.
Phase 2 (the reading chose the post-hoc tokens, 12-17; fixed in the note before any run): FM (no tokens; E069's
network through gsclab.fcgs_train_heldout) and FMpT, FDpT, FDrpT (gsclab.fcgs_token_train mode=evaluate) on every
part of heldout100b, lambda 1e-4 / 4e-4 / 16e-4, seeds 0 and 1 (outputs/E077/phase2/lmb<l>/<arm>_seed<s>):
  saving    per scene s_i = 100 x mean over (lambda, seed) of (B_c - B_arm) / B_c, paired by lambda and seed, with
            B = the main symbols' ideal bits + the tokens' bits;
  rule      1. mean(s) > 2 SE(s); 2. the mean without any one scene > 0; 3. for each lambda, the mean over scenes and
            seeds > 0; 4. mean(s) >= 0.5 % (1-3 only: "a small effect") — E069's 1-4;
  H77-T     FMpT vs FM meets 1-4; H77-D: FDpT vs FMpT and FDpT vs FDrpT both meet 1-4.
Descriptive: the same savings with the coded bits (the coder's main bits + the tokens' bits), per stream, per seed;
the tokens' share of the bits; the decode checks (outputs/E077/phase2/check/lmb0.0004/<arm>_seed0).

    python -m gsclab.analysis.fcgs_token
"""
import argparse
import json
import math
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block

NOTE = NOTES / "E077_fcgs_part_token.md"
EXPLORE = OUTPUTS / "E077" / "explore" / "lmb0.0004"
E069 = OUTPUTS / "E069" / "lmb0.0004"
STREAMS = ("fea", "feq", "geo")
PLAIN = ("FM", "FD", "FDr")
POSTHOC = ("FMpT", "FDpT", "FDrpT")
LINE, EXTRA_LINE = 0.5, 0.25
SCENES = 20


def per_scene(path: Path) -> dict | None:
    """{scene: {stream: {"ideal", "token_bits"}}} of a run's dev results (E069's or E077's), or None if absent."""
    if not path.exists():
        return None
    r = json.loads(path.read_text())
    info = r.get("fcgs_token") or r.get("fcgs")
    scenes = info.get("dev") or info.get("scenes")
    return {sid: {s: {"ideal": v[s]["ideal"], "token_bits": v[s].get("token_bits", 0)} for s in STREAMS}
            for sid, v in scenes.items()}


def runs(explore: Path = EXPLORE, e069: Path = E069) -> dict:
    out = {}
    for arm in PLAIN:
        for seed in (0, 1):
            out[(arm, seed)] = per_scene(e069 / f"{arm}_seed{seed}_80k" / "results.json")
    for arm in POSTHOC:
        for seed in (0, 1):
            out[(arm, seed)] = per_scene(explore / f"{arm}_seed{seed}" / "results.json")
    out[("FMt", 0)] = per_scene(explore / "FMt_seed0" / "results.json")
    return out


def total(scene: dict, streams=STREAMS, tokens: bool = True) -> float:
    return sum(scene[s]["ideal"] + (scene[s]["token_bits"] if tokens else 0) for s in streams)


def savings(ref: dict, arm: dict, streams=STREAMS) -> dict[str, float]:
    return {sid: 100.0 * (total(ref[sid], streams) - total(arm[sid], streams)) / total(ref[sid], streams)
            for sid in ref if sid in arm}


def stats(values: list[float]) -> dict:
    n = len(values)
    mean = sum(values) / n if n else float("nan")
    se = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "se": se, "positive": sum(v > 0 for v in values)}


def seed_mean(rs: dict, arm: str, ref: str, streams=STREAMS) -> dict[str, float]:
    """Each scene's saving of `arm` against `ref` (same seed), averaged over seeds 0 and 1."""
    per_seed = [savings(rs[(ref, s)], rs[(arm, s)], streams) for s in (0, 1)]
    return {sid: (per_seed[0][sid] + per_seed[1][sid]) / 2 for sid in per_seed[0] if sid in per_seed[1]}


def complete(rs: dict) -> bool:
    return all(v is not None and len(v) == SCENES for v in rs.values())


def reading(rs: dict) -> dict:
    """Phase 1's reading, once every run is in."""
    if not complete(rs):
        return {}
    a = stats(list(savings(rs[("FM", 0)], rs[("FMt", 0)]).values()))
    b = stats(list(savings(rs[("FMpT", 0)], rs[("FMt", 0)]).values()))
    p = stats(list(seed_mean(rs, "FMpT", "FM").values()))
    ok_a = a["mean"] >= LINE and a["mean"] > 2 * a["se"]
    ok_b = b["mean"] >= EXTRA_LINE
    ok_p = p["mean"] >= LINE and p["mean"] > 2 * p["se"]
    phase2 = "trained" if ok_a and ok_b else ("posthoc" if ok_p else "none")
    return {"A": a, "B": b, "P": p, "ok": {"A": ok_a, "B": ok_b, "P": ok_p}, "phase2": phase2}


def num(v: float, digits: int = 3, sign: bool = False) -> str:
    if v is None or v != v:
        return "—"
    return (f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}").replace("-", "−")


def cell(st: dict) -> str:
    return f"{num(st['mean'], 3, True)} ± {num(st['se'], 3)} ({st['positive']}/{st['n']})"


def block(rs: dict) -> str:
    lines = ["### 第1段の集計（`python -m gsclab.analysis.fcgs_token` が自動生成。devの20シーン、全部分、λ4e-4。"
             "主な記号の理想のビット＋Tokenのビット、%）", ""]
    have = [f"{a} s{s}" for (a, s), v in rs.items() if v is not None]
    lines += ["揃ったrun：" + ("、".join(have) if have else "まだない"), ""]
    rows = [("FMt vs FM（seed 0）", ("FM", 0), ("FMt", 0)), ("FMt vs FMpT（seed 0）", ("FMpT", 0), ("FMt", 0))]
    for arm, ref in (("FMpT", "FM"), ("FDpT", "FMpT"), ("FDpT", "FDrpT"), ("FD", "FM"), ("FD", "FDr")):
        rows += [(f"{arm} vs {ref}（seed {s}）", (ref, s), (arm, s)) for s in (0, 1)]
    lines += ["| 比べ | 主な記号＋Token | fea | feq | geo |", "|---|---|---|---|---|"]
    for name, ref, arm in rows:
        if rs.get(ref) is None or rs.get(arm) is None:
            continue
        main = stats(list(savings(rs[ref], rs[arm]).values()))
        per = [stats(list(savings(rs[ref], rs[arm], (s,)).values())) for s in STREAMS]
        lines.append(f"| {name} | {cell(main)} | " + " | ".join(num(p["mean"], 3, True) for p in per) + " |")
    if rs.get(("FMt", 0)) is not None:
        share = [100.0 * sum(v[s]["token_bits"] for s in STREAMS) / total(v) for v in rs[("FMt", 0)].values()]
        lines += ["", f"- FMtのTokenのビットの割合（シーンの平均）：{num(sum(share) / len(share), 4)}%。"]
    out = reading(rs)
    lines.append("")
    if not out:
        lines.append("- 第1段の読み方：7本（FMt seed 0、FMpT・FDpT・FDrpTのseed 0・1）が揃ってから。")
    else:
        text = {"trained": "第2段は「学ぶToken」（FMt・FDt・FDrt）", "posthoc": "第2段は「学ばずに足すToken」（FMpT・FDpT・FDrpT）",
                "none": "第2段は回さない（部分ごとのTokenは、devで主な記号の0.5%に届かない）"}[out["phase2"]]
        mark = {True: "成り立つ", False: "成り立たない"}
        lines.append(f"- 第1段の読み方（事前に固定）：A（FMt vs FM {num(out['A']['mean'], 3, True)}% ± {num(out['A']['se'], 3)}）"
                     f"{mark[out['ok']['A']]}、B（FMt vs FMpT {num(out['B']['mean'], 3, True)}%）{mark[out['ok']['B']]}、"
                     f"P（FMpT vs FM、seedの平均 {num(out['P']['mean'], 3, True)}% ± {num(out['P']['se'], 3)}）"
                     f"{mark[out['ok']['P']]}。→ {text}。")
    return "\n".join(lines + [""]) + "\n"


# ---------------------------------------------------------------- phase 2 (heldout100b)

PHASE2 = OUTPUTS / "E077" / "phase2"
LAMBDAS = ("0.0001", "0.0004", "0.0016")
SEEDS = (0, 1)
PHASE2_ARMS = ("FM",) + POSTHOC
HELDOUT = 100
COMPARISONS = (("FMpT", "FM"), ("FDpT", "FMpT"), ("FDpT", "FDrpT"))     # (arm, reference)


def heldout_scenes(path: Path) -> dict | None:
    """{scene: {stream: {"ideal", "coded", "token_bits"}}} of a phase-2 run, or None if absent (FM's results come
    from gsclab.fcgs_train_heldout, the post-hoc arms' from gsclab.fcgs_token_train; both list "scenes")."""
    if not path.exists():
        return None
    r = json.loads(path.read_text())
    info = r.get("fcgs_token") or r.get("fcgs")
    return {sid: {s: {"ideal": v[s]["ideal"], "coded": v[s].get("coded"), "token_bits": v[s].get("token_bits", 0)}
                  for s in STREAMS} for sid, v in info["scenes"].items()}


def phase2_runs(root: Path = PHASE2) -> dict:
    return {(arm, lam, seed): heldout_scenes(root / f"lmb{lam}" / f"{arm}_seed{seed}" / "results.json")
            for arm in PHASE2_ARMS for lam in LAMBDAS for seed in SEEDS}


def bits(scene: dict, key: str = "ideal", streams=STREAMS) -> float:
    """B: the streams' main bits (ideal or coded) plus their tokens' bits (sent as they are in either case)."""
    return sum(scene[s][key] + scene[s]["token_bits"] for s in streams)


def heldout_savings(rs: dict, ref: str, arm: str, key: str = "ideal", streams=STREAMS, seeds=SEEDS) -> dict:
    """Per scene s_i (%), the mean over the (lambda, seed) pairs both arms have; per lambda the mean over scenes and
    seeds; the number of pairs."""
    ps = [(lam, rs[(ref, lam, seed)], rs[(arm, lam, seed)]) for lam in LAMBDAS for seed in seeds
          if rs.get((ref, lam, seed)) is not None and rs.get((arm, lam, seed)) is not None]
    if not ps:
        return {}
    scenes = sorted(set.intersection(*(set(a) & set(b) for _, a, b in ps)))
    per, per_lam = {sc: [] for sc in scenes}, {}
    for lam, a, b in ps:
        for sc in scenes:
            ra, rb = bits(a[sc], key, streams), bits(b[sc], key, streams)
            v = 100.0 * (ra - rb) / ra
            per[sc].append(v)
            per_lam.setdefault(lam, []).append(v)
    return {"scenes": {sc: sum(v) / len(v) for sc, v in per.items()},
            "per_lambda": {lam: sum(v) / len(v) for lam, v in per_lam.items()}, "pairs": len(ps)}


def rule(sv: dict) -> dict:
    """The note's 1-4 (E069's) on the per-scene savings."""
    s = list(sv["scenes"].values())
    n = len(s)
    mean = sum(s) / n
    se = math.sqrt(sum((v - mean) ** 2 for v in s) / (n - 1) / n) if n > 1 else float("inf")
    drop = min((sum(s) - v) / (n - 1) for v in s) if n > 1 else float("-inf")
    out = {"n": n, "mean": mean, "se": se, "drop_one_min": drop, "c1": mean > 2 * se, "c2": drop > 0,
           "c3": len(sv["per_lambda"]) == len(LAMBDAS) and all(v > 0 for v in sv["per_lambda"].values()),
           "c4": mean >= LINE}
    out["met"] = out["c1"] and out["c2"] and out["c3"] and out["c4"]
    out["small"] = out["c1"] and out["c2"] and out["c3"] and not out["c4"]
    return out


def hypotheses(rs: dict) -> dict:
    """H77-T and H77-D, once every phase-2 run is in (24 runs, each with the held-out scenes)."""
    out = {}
    for arm, ref in COMPARISONS:
        sv = heldout_savings(rs, ref, arm)
        out[(arm, ref)] = {"savings": sv, "rule": rule(sv) if sv and len(sv["scenes"]) > 1 else None}
    complete = all(v is not None for v in rs.values()) and \
        all(out[c]["savings"]["pairs"] == len(LAMBDAS) * len(SEEDS) for c in COMPARISONS)
    met = lambda c: out[c]["rule"] is not None and out[c]["rule"]["met"]          # noqa: E731
    out["H77-T"] = complete and met(("FMpT", "FM"))
    out["H77-D"] = complete and met(("FDpT", "FMpT")) and met(("FDpT", "FDrpT"))
    out["complete"] = complete
    return out


def decode_checks(root: Path = PHASE2) -> dict:
    out = {}
    for arm in POSTHOC:
        p = root / "check" / "lmb0.0004" / f"{arm}_seed0" / "results.json"
        out[arm] = json.loads(p.read_text())["fcgs_token"]["all_equal"] if p.exists() else None
    return out


def rule_row(name: str, sv: dict, r: dict | None) -> str:
    if r is None:
        return f"| {name} | — | — | — | — | — | — |"
    lams = " / ".join(num(sv["per_lambda"].get(lam), 3, True) for lam in LAMBDAS)
    yes = lambda b: "○" if b else "×"                                             # noqa: E731
    return (f"| {name} | {r['n']} | {num(r['mean'], 3, True)} ± {num(r['se'], 3)} | {num(r['drop_one_min'], 3, True)} "
            f"| {lams} | {yes(r['c1'])}{yes(r['c2'])}{yes(r['c3'])}{yes(r['c4'])} | "
            f"{'成り立つ' if r['met'] else ('小さな効き目' if r['small'] else '成り立たない')} |")


def block2(rs: dict, checks: dict | None = None) -> str:
    lines = ["### 第2段の集計（`python -m gsclab.analysis.fcgs_token` が自動生成。heldout100bの全部分。"
             "主な記号のビット＋Tokenのビット、%。事前に固定した基準をそのまま当てる）", ""]
    if checks is not None:
        mark = {True: "一致", False: "不一致", None: "まだ"}
        lines += ["復号の確かめ（λ4e-4・seed 0、devの最初の3シーンの最初の部分）：" +
                  "、".join(f"{arm} {mark[v]}" for arm, v in checks.items()), ""]
    have = {lam: sum(1 for (a, l, s), v in rs.items() if l == lam and v is not None) for lam in LAMBDAS}
    lines += ["揃ったrun（λごとに8本：FM・FMpT・FDpT・FDrpT × seed 0・1）：" +
              "、".join(f"{lam} {c}/8" for lam, c in have.items()), ""]
    if not any(v is not None for v in rs.values()):
        return "\n".join(lines) + "\n"
    h = hypotheses(rs)
    lines += ["節約（理想のビット。シーンごとにλとseedで平均。1〜4：平均 > 2 SE、1シーン抜きの最小 > 0、λごとの平均 > 0、"
              "平均 ≥ 0.5%）：", "",
              "| 比べ | シーン | 平均 ± SE | 1シーン抜きの最小 | λ 1e-4 / 4e-4 / 16e-4 | 1 2 3 4 | 判定 |",
              "|---|---|---|---|---|---|---|"]
    for arm, ref in COMPARISONS:
        lines.append(rule_row(f"{arm} vs {ref}", h[(arm, ref)]["savings"], h[(arm, ref)]["rule"]))
    tail = "" if h["complete"] else "（runが揃っていない）"
    lines += ["", f"- **H77-T**（FMpT vs FM）：{'成り立つ' if h['H77-T'] else '成り立たない'}{tail}",
              f"- **H77-D**（FDpT vs FMpT と FDpT vs FDrpT）：{'成り立つ' if h['H77-D'] else '成り立たない'}{tail}", "",
              "記述（判定に使わない）：同じ節約の、算術符号のビット・streamごと・seedごと：", "",
              "| 比べ | 量 | 平均（%） | λ 1e-4 / 4e-4 / 16e-4 |", "|---|---|---|---|"]
    for arm, ref in COMPARISONS:
        rows = [("主な記号＋Token（算術符号）", {"key": "coded"})] + \
            [(f"{s}（理想）", {"streams": (s,)}) for s in STREAMS] + \
            [(f"seed {seed}（理想）", {"seeds": (seed,)}) for seed in SEEDS]
        for label, kw in rows:
            if kw.get("key") == "coded" and any(v is not None and any(x[s]["coded"] is None for x in v.values()
                                                                     for s in STREAMS) for v in rs.values()):
                continue
            sv = heldout_savings(rs, ref, arm, **kw)
            if sv:
                m = sum(sv["scenes"].values()) / len(sv["scenes"])
                lines.append(f"| {arm} vs {ref} | {label} | {num(m, 3, True)} | "
                             + " / ".join(num(sv["per_lambda"].get(lam), 3, True) for lam in LAMBDAS) + " |")
    for arm in POSTHOC:
        share = [100.0 * sum(v[sc][s]["token_bits"] for s in STREAMS) / bits(v[sc])
                 for (a, _, _), v in rs.items() if a == arm and v is not None for sc in v]
        if share:
            lines.append(f"\n- {arm}のTokenのビットの割合（シーン・λ・seedの平均）：{num(sum(share) / len(share), 4)}%。")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    text = block(runs())
    rs2 = phase2_runs()
    checks = decode_checks()
    if any(v is not None for v in rs2.values()) or any(v is not None for v in checks.values()):
        text += "\n" + block2(rs2, checks)
    replace_block(NOTE, text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
