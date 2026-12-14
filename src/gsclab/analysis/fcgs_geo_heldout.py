"""E074 phase 2 (docs/experiments/E074_fcgs_geo_context.md, section 第2段, fixed 12-14 12:45 before any comparison of
phase 1): the held-out block of the note (between <!-- phase2:start --> and <!-- phase2:end -->, after phase 1's
results block), the criteria as written:
  quantity  per held-out scene, the main symbols' ideal bits B = fea + feq + geo summed over the scene's parts; fea
            and feq are E069's FM's at the same lambda and seed (every arm alike), geo is the arm's;
  saving    s_i = 100 x mean over (lambda, seed) of (B_ref - B_arm) / B_ref, the arms paired by lambda and seed
            (gsclab.analysis.fcgs_dictionary.savings);
  rule      E069's 1-4 (gsclab.analysis.fcgs_dictionary.rule): mean(s) > 2 SE(s) over scenes; the mean without any
            one scene > 0; each lambda's mean over scenes and seeds > 0; mean(s) >= 0.5 (1-3 alone: a small effect);
  H74-C     VM vs G0 meets 1-4;  H74-D  VD vs VM and VD vs VR both meet 1-4;
  speed     when H74-C holds, VM's geo decode time (gsclab.fcgs_geo_heldout decode_time: dev's first 3 scenes'
            first parts) at most 2x G0's is recorded as practical; above it, its cost (H74-C stays as it is);
  next      the note's three branches.
Descriptive: the same savings with the bits the arithmetic coder writes, and in geo alone; E069's FM's own geo
against G0 (whether G0 reproduces it on these scenes); bits per Gaussian per arm and lambda.

    python -m gsclab.analysis.fcgs_geo_heldout
"""
import argparse
import json
import re
from pathlib import Path

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, link, wandb_links
from .fcgs_dictionary import LAMBDAS, SEEDS, num, rule, rule_row, savings

NOTE = NOTES / "E074_fcgs_geo_context.md"
PHASE2 = OUTPUTS / "E074" / "phase2"
EXPLORE = OUTPUTS / "E074" / "explore" / "lmb0.0004"
ARMS = ("G0", "VM", "VD", "VR")
COMPARISONS = (("VM", "G0"), ("VD", "VM"), ("VD", "VR"))       # (test, reference)
SCENES = 100
SPEED_LIMIT = 2.0
START, END = "<!-- phase2:start -->", "<!-- phase2:end -->"


def info(path: Path) -> dict | None:
    f = path / "results.json"
    return json.loads(f.read_text())["fcgs_geo"] if f.exists() else None


def training_dir(arm: str, lam: str, seed: int, v_star: str | None) -> Path:
    """Where an arm's trained run is: phase 1's for G0 and VM (= V*) at lambda 4e-4, seed 0; phase 2's otherwise."""
    if lam == "0.0004" and seed == 0 and arm in ("G0", "VM"):
        return EXPLORE / f"{'G0' if arm == 'G0' else v_star}_seed0"
    return PHASE2 / f"lmb{lam}" / f"{arm}_seed{seed}"


def heldout_runs(folder: Path = PHASE2 / "heldout") -> tuple[dict, list[str]]:
    """{(arm, lam, seed): {scene: {"fea", "feq", "geo", "gaussians"}}} with fea and feq from FM's held-out run at the
    same lambda and seed and geo from the arm's; ("FM", lam, seed) with FM's own geo. Also the mismatches (a scene
    whose Gaussians differ between an arm's run and FM's: they did not read the same parts)."""
    out, mismatches = {}, []
    for lam in LAMBDAS:
        for seed in SEEDS:
            fm = info(folder / f"lmb{lam}" / f"FM_seed{seed}")
            if fm is None:
                continue
            fm = fm["heldout"]
            out[("FM", lam, seed)] = fm
            for arm in ARMS:
                run = info(folder / f"lmb{lam}" / f"{arm}_seed{seed}")
                if run is None:
                    continue
                per = {}
                for scene, v in run["heldout"].items():
                    if scene not in fm:
                        continue
                    if v["gaussians"] != fm[scene]["gaussians"]:
                        mismatches.append(f"{arm} lmb{lam} seed{seed} {scene[:12]}")
                    per[scene] = {"fea": fm[scene]["fea"], "feq": fm[scene]["feq"], "geo": v["geo"],
                                  "gaussians": v["gaussians"]}
                out[(arm, lam, seed)] = per
    return out, mismatches


def hypotheses(runs: dict) -> dict:
    full = len(LAMBDAS) * len(SEEDS)
    out = {}
    for test, ref in COMPARISONS:
        sv = savings(runs, ref, test)
        r = rule(sv) if sv and len(sv["scenes"]) > 1 else None
        out[(test, ref)] = {"savings": sv, "rule": r,
                            "complete": bool(sv) and sv["pairs"] == full and len(sv["scenes"]) == SCENES}
    complete = all(v["complete"] for v in out.values())
    out["complete"] = complete
    out["H74-C"] = complete and out[("VM", "G0")]["rule"]["met"]
    out["H74-D"] = complete and out[("VD", "VM")]["rule"]["met"] and out[("VD", "VR")]["rule"]["met"]
    return out


def speed(folder: Path = PHASE2 / "decode_time") -> dict | None:
    return info(folder)


def next_step(h: dict) -> str:
    if not h["complete"]:
        return "runが揃ってから読む。"
    if h["H74-C"] and not h["H74-D"]:
        return ("H74-Cが成り立ち、H74-Dが成り立たない：文脈の改善として記録し、辞書の成果とは呼ばない。"
                "次は、仮説H-B（Scene Token）を、VMの問い合わせの上で事前登録する。")
    if h["H74-C"] and h["H74-D"]:
        return ("H74-CとH74-Dがどちらも成り立つ：同じ新しい文脈で、学んだ辞書が、同じ大きさのMLPと乱数で固定した表に勝つ。"
                "次は、項目の役割（使われ方、消したときの差）と、別のデータセットでの確かめを事前登録する。")
    return ("H74-Cが成り立たない：devでの効き目が、取っておくシーンでは再現しない、と記録する。"
            "次は、H-Bを元の問い合わせの上で事前登録する。")


def speed_line(h: dict, sp: dict | None) -> str:
    if sp is None:
        return "- 速さ：復号の時間はまだない。"
    arm, ref = sp["arm"], sp["reference_arm"]
    a, b = sp["subjects"][arm], sp["subjects"][ref]
    text = (f"- 速さ（devの最初の{len(a['dev'])}シーンの最初の部分、{sp['repeats']}回の中央値の和）："
            f"{arm} {a['seconds']:.2f}秒（うち位置の特徴 {a['geometry_seconds']:.2f}秒）、{ref} {b['seconds']:.2f}秒、"
            f"比 {sp['ratio']:.2f}。復号した記号は{'すべて一致' if sp['all_equal'] else '一致しないものがある'}。")
    if h.get("H74-C"):
        text += "実用の範囲（2倍以下）。" if sp["ratio"] <= SPEED_LIMIT else f"2倍を超える（代価：{sp['ratio']:.2f}倍）。"
    return text


def per_gaussian(runs: dict, arm: str, lam: str, streams) -> float:
    """Bits per Gaussian over every scene, the mean over the seeds present."""
    vals = []
    for seed in SEEDS:
        r = runs.get((arm, lam, seed))
        if r:
            bits = sum(v[s]["ideal"] for v in r.values() for s in streams)
            vals.append(bits / sum(v["gaussians"] for v in r.values()))
    return sum(vals) / len(vals) if vals else float("nan")


def counts(v_star: str | None) -> dict:
    trained = sum(1 for lam in LAMBDAS for seed in SEEDS for arm in ARMS
                  if v_star and (training_dir(arm, lam, seed, v_star) / "results.json").exists())
    held = sum(1 for lam in LAMBDAS for seed in SEEDS for arm in ARMS
               if (PHASE2 / "heldout" / f"lmb{lam}" / f"{arm}_seed{seed}" / "results.json").exists())
    fm = sum(1 for lam in LAMBDAS for seed in SEEDS
             if (PHASE2 / "heldout" / f"lmb{lam}" / f"FM_seed{seed}" / "results.json").exists())
    return {"trained": trained, "heldout": held, "fm": fm}


def v_star_of_runs(folder: Path = PHASE2) -> str | None:
    for path in sorted(folder.glob("lmb*/*_seed*/results.json")):
        v = json.loads(path.read_text())["fcgs_geo"].get("v_star")
        if v:
            return v
    return None


def block(folder: Path = PHASE2) -> str:
    v_star = v_star_of_runs(folder)
    c = counts(v_star)
    n = len(LAMBDAS) * len(SEEDS)
    lines = ["### 第2段の集計（`python -m gsclab.analysis.fcgs_geo_heldout` が自動生成。取っておく100シーン、全部分。"
             "事前に固定した基準をそのまま当てる）", "",
             f"V* = {v_star or '—'}。揃ったrun：学ぶrun {c['trained']}/{len(ARMS) * n}、取っておくシーンでの測り "
             f"{c['heldout']}/{len(ARMS) * n}、E069のFMの測り {c['fm']}/{n}", ""]
    runs, mismatches = heldout_runs(folder / "heldout")
    if mismatches:
        lines += [f"注意：armとFMで、Gaussianの数が違うシーンがある（{len(mismatches)}件：{', '.join(mismatches[:5])}）。", ""]
    if not any(k[0] in ARMS for k in runs):
        return "\n".join(lines + ["取っておくシーンでの測りが、まだない。", ""]) + "\n"
    h = hypotheses(runs)
    lines += ["節約（主な記号の理想のビット、%。シーンごとにλとseedで平均。1〜4：平均 > 2 SE、1シーン抜きの最小 > 0、"
              "λごとの平均 > 0、平均 ≥ 0.5%）：", "",
              "| 比べ | シーン | 平均 ± SE | 1シーン抜きの最小 | λ 1e-4 / 4e-4 / 16e-4 | 1 2 3 4 | 判定 |",
              "|---|---|---|---|---|---|---|"]
    for test, ref in COMPARISONS:
        v = h[(test, ref)]
        lines.append(rule_row(f"{test} vs {ref}", v["savings"], v["rule"]))
    tail = "" if h["complete"] else "（runが揃っていない）"
    lines += ["", f"- **H74-C**（VM vs G0）：{'成り立つ' if h['H74-C'] else '成り立たない'}{tail}",
              f"- **H74-D**（VD vs VM と VD vs VR）：{'成り立つ' if h['H74-D'] else '成り立たない'}{tail}",
              speed_line(h, speed(folder / "decode_time")), f"- その後：{next_step(h)}", ""]
    lines += ["記述（判定に使わない）：同じ節約の、実際の符号化のビットとgeoだけ。E069のFMのgeoとG0：", "",
              "| 比べ | 量 | 平均（%） | λ 1e-4 / 4e-4 / 16e-4 |", "|---|---|---|---|"]
    for test, ref in COMPARISONS + (("G0", "FM"),):
        kinds = ((("geo（理想）", {"streams": ("geo",)}),) if ref == "FM" else
                 (("主な記号（実際の符号化）", {"key": "coded"}), ("geo（理想）", {"streams": ("geo",)}),
                  ("geo（実際の符号化）", {"streams": ("geo",), "key": "coded"})))
        for label, kw in kinds:
            sv = savings(runs, ref, test, **kw)
            if sv:
                m = sum(sv["scenes"].values()) / len(sv["scenes"])
                lines.append(f"| {test} vs {ref} | {label} | {num(m, 3, True)} | "
                             + " / ".join(num(sv["per_lambda"].get(lam), 3, True) for lam in LAMBDAS) + " |")
    links = wandb_links()
    lines += ["", "ビット/個（100シーンの合計、seedで平均。主な記号 / geo）：", "",
              "| arm | " + " | ".join(f"λ {lam}" for lam in LAMBDAS) + " | W&B（取っておくシーンでの測り、seed 0、λ順） |",
              "|---|" + "---|" * (len(LAMBDAS) + 1)]
    for arm in ARMS + ("FM",):
        cells = [f"{num(per_gaussian(runs, arm, lam, ('fea', 'feq', 'geo')), 3)} / {num(per_gaussian(runs, arm, lam, ('geo',)), 3)}"
                 for lam in LAMBDAS]
        urls = []
        for lam in LAMBDAS:
            path = PHASE2 / "heldout" / f"lmb{lam}" / f"{arm}_seed0"
            urls.append(link(links.get(str(path.relative_to(ROOT)), "")) if path.is_relative_to(ROOT) else "")
        lines.append(f"| {arm} | " + " | ".join(cells) + f" | {' '.join(u for u in urls if u) or '—'} |")
    return "\n".join(lines + [""]) + "\n"


def replace(note: Path, body: str):
    text = note.read_text()
    pattern = re.compile(re.escape(START) + r"\n.*?" + re.escape(END), re.S)
    if pattern.search(text):
        text = pattern.sub(lambda m: START + "\n" + body + END, text)
    else:
        text = text.rstrip() + "\n\n" + START + "\n" + body + END + "\n"
    note.write_text(text)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    replace(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
