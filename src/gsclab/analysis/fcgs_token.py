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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    replace_block(NOTE, block(runs()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
