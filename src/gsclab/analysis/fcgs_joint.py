"""E080 (docs/experiments/E080_fcgs_joint_fea.md), phase 1 (dev, lambda 4e-4, seed 0): the readings D1, D2, J1 and
phase 2's form, as the note's results block.

Per run (outputs/E080/phase1/<arm>_seed0/results.json, gsclab.fcgs_joint_train), per dev scene: the objective
J = D_test + lambda x main bits / (N x 56), the bits per Gaussian, PSNR, SSIM, LPIPS. The objective's saving of arm a
against arm b on a scene: s = 100 (J_b - J_a) / (lambda x bits_b / 56) (bits per Gaussian), the J difference as a
share of b's rate term. Readings (fixed before any run): D1 s(FDj vs FMj) mean >= 0.5 % and > 2 SE; D2 s(FDj vs
FDrj) mean >= 0.5 %; J1 s(FMj vs FM) mean >= 0.5 % and > 2 SE; D1 and D2 -> phase 2 "D" (H80-D and H80-J); else J1
-> "J" (H80-J only); else "none".

    python -m gsclab.analysis.fcgs_joint
"""
import argparse
import json
import math
from pathlib import Path

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, link, replace_block, wandb_links

NOTE = NOTES / "E080_fcgs_joint_fea.md"
RUNS = OUTPUTS / "E080" / "phase1"
LAM = 0.0004
ARMS = ("FMj", "FDj", "FDrj", "FRj", "FM", "FD", "FDr", "FR")
MIN = 0.5


def run(path: Path) -> dict | None:
    f = path / "results.json"
    if not f.exists():
        return None
    return json.loads(f.read_text())["fcgs_joint"]["dev"]["quality"]


def runs(folder: Path = RUNS) -> dict:
    return {a: r for a in ARMS if (r := run(folder / f"{a}_seed0")) is not None}


def saving(rs: dict, a: str, b: str) -> dict | None:
    if a not in rs or b not in rs:
        return None
    scenes = sorted(set(rs[a]) & set(rs[b]))
    per = [100.0 * (rs[b][s]["objective"] - rs[a][s]["objective"]) / (LAM * rs[b][s]["bits_per_gaussian"] / 56)
           for s in scenes]
    mean = sum(per) / len(per)
    sd = math.sqrt(sum((x - mean) ** 2 for x in per) / (len(per) - 1)) if len(per) > 1 else float("nan")
    return {"scenes": len(per), "mean": mean, "se": sd / math.sqrt(len(per)), "positive": sum(x > 0 for x in per),
            "per_scene": dict(zip(scenes, per))}


def readings(rs: dict) -> dict:
    need = ("FMj", "FDj", "FDrj", "FM")
    if any(a not in rs for a in need):
        return {}
    d1 = saving(rs, "FDj", "FMj")
    d2 = saving(rs, "FDj", "FDrj")
    j1 = saving(rs, "FMj", "FM")
    ok = {"D1": d1["mean"] >= MIN and d1["mean"] > 2 * d1["se"], "D2": d2["mean"] >= MIN,
          "J1": j1["mean"] >= MIN and j1["mean"] > 2 * j1["se"]}
    phase2 = "D" if ok["D1"] and ok["D2"] else ("J" if ok["J1"] else "none")
    return {"savings": {"D1": d1, "D2": d2, "J1": j1}, "ok": ok, "phase2": phase2}


def interaction(rs: dict) -> dict | None:
    """(FDj - FMj) - (FD - FM): the per-scene difference of the two savings (descriptive)."""
    a, b = saving(rs, "FDj", "FMj"), saving(rs, "FD", "FM")
    if a is None or b is None:
        return None
    per = [a["per_scene"][s] - b["per_scene"][s] for s in a["per_scene"] if s in b["per_scene"]]
    mean = sum(per) / len(per)
    sd = math.sqrt(sum((x - mean) ** 2 for x in per) / (len(per) - 1))
    return {"mean": mean, "se": sd / math.sqrt(len(per)), "scenes": len(per)}


def num(v: float, digits: int = 3, sign: bool = False) -> str:
    return "—" if v != v else (f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}").replace("-", "−")


def block(rs: dict, folder: Path = RUNS) -> str:
    links = wandb_links()
    lines = ["### 第1段の集計（`python -m gsclab.analysis.fcgs_joint` が自動生成。devの20シーン、λ4e-4、seed 0）", "",
             "| arm | 目的J（平均） | ビット/個 | PSNR | SSIM | LPIPS | W&B |", "|---|---|---|---|---|---|---|"]
    for a in ARMS:
        if a not in rs:
            continue
        q = rs[a].values()
        n = len(rs[a])
        path = folder / f"{a}_seed0"
        rel = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else ""
        lines.append(f"| {a} | {sum(x['objective'] for x in q) / n:.6g} | {num(sum(x['bits_per_gaussian'] for x in q) / n)} | "
                     f"{num(sum(x['psnr'] for x in q) / n)} | {num(sum(x['ssim'] for x in q) / n, 4)} | "
                     f"{num(sum(x['lpips'] for x in q) / n, 4)} | {link(links.get(rel, ''))} |")
    lines += ["", "目的の節約s（%、レートの項に対する割合。シーンの平均 ± SE、正のシーン）：", "",
              "| 比べ | s | 正のシーン |", "|---|---|---|"]
    for a, b in (("FDj", "FMj"), ("FDj", "FDrj"), ("FMj", "FM"), ("FDj", "FD"), ("FDrj", "FDr"), ("FRj", "FR"),
                 ("FMj", "FRj"), ("FD", "FM")):
        s = saving(rs, a, b)
        if s:
            lines.append(f"| {a} vs {b} | {num(s['mean'], 3, True)} ± {num(s['se'])} | {s['positive']}/{s['scenes']} |")
    it = interaction(rs)
    if it:
        lines.append(f"| 交互作用 (FDj − FMj) − (FD − FM) | {num(it['mean'], 3, True)} ± {num(it['se'])} | |")
    r = readings(rs)
    if r:
        ok = r["ok"]
        verdict = {"D": "第2段でH80-DとH80-Jを確かめる", "J": "第2段ではH80-Jだけを確かめる",
                   "none": "第2段は回さない"}[r["phase2"]]
        lines += ["", f"読み方（事前に固定）：D1 {'成り立つ' if ok['D1'] else '成り立たない'}、"
                      f"D2 {'成り立つ' if ok['D2'] else '成り立たない'}、J1 {'成り立つ' if ok['J1'] else '成り立たない'} → "
                      f"**{verdict}**。", ""]
    else:
        lines += ["", "読み方（事前に固定）は、FMj・FDj・FDrj・FMがそろってから当てる。", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    replace_block(NOTE, block(runs()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
