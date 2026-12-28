"""E095 (docs/experiments/E095_fcgs_standard_scenes.md): the head trained on DL3DV's scenes, on the 13 standard scenes of 3DGS compression (3DGS's public models), at FCGS's rates 1e-4, 4e-4, 16e-4.
Judged on the ten scenes that no development has seen (JUDGED); the tables also give all 13.

Every question is read on real files, as E094's are (the addendum of 2026-12-28 on real files):

  outputs/E095/files/lmb<rate>/<F0 | FM_seed<s> | still_seed<s> | learning_seed<s> | fresh_seed<s>>/{encode,decode}/results.json      gsclab.fcgs_rate_files, codec=rapid
                                                         (gsclab.analysis.fcgs_rapid_rates.load; the untaught head, `fresh`, at 4e-4 alone)
  outputs/E095/base/lmb<rate>/results.json               gsclab.fcgs_base_bits: FCGS with its own coder, and "side": positions, mask, hyperpriors (beside F0's files, a description)
  outputs/E095/quality/results.json                      gsclab.fcgs_rate_quality: the pictures (the same for every arm of a rate)
  outputs/E094/rapid/lmb<rate>/...                       the same arms' files of FCGS's own test list (H95-C)
  outputs/E093/rapid/lmb0.0004/...                       learning's and still's files of heldout100f (H95-A's line over the scenes' sizes)

    python -m gsclab.analysis.fcgs_standard_rates            # the note's block
    python -m gsclab.analysis.fcgs_standard_rates arms       # what the queue measures: E093's still, learning and fresh with the head that E094's file names
"""
import json
import math
import sys
from pathlib import Path

import yaml

from ..paths import CONFIGS, OUTPUTS
from ..standard_scenes import SCENES
from . import fcgs_rapid_rates as RR
from .baselines import NOTES, replace_block
from .fcgs_combined_rates import MIB, MIDDLE, RATES, SHORT, WAYS, curve_change, main_bits, scenes_of, signed, why
from .fcgs_posterior_source import SEEDS, STREAMS, cell, criteria, stats

NOTE = NOTES / "E095_fcgs_standard_scenes.md"
E093, E095 = OUTPUTS / "E093", OUTPUTS / "E095"
SEEN = ("counter", "kitchen", "bonsai")                        # development has used them
JUDGED = tuple(s for s in SCENES if s not in SEEN)
NAMES = {"mipnerf360": "Mip-NeRF 360", "tandt": "Tanks and Temples", "blending": "Deep Blending"}
CARRIES, PARTLY = 2 / 3, 1 / 3                                  # H95-C's lines, of the gain on DL3DV's test list
HELD = 100                                                      # scenes of heldout100f


def arms(ways: Path = WAYS, named: Path = CONFIGS / "fcgs" / "e093_scenes.yaml") -> dict:
    """{"still", "learning", "fresh"}: E093's names with the head that E094 measures."""
    head = yaml.safe_load(ways.read_text())["head"]
    return {k: v.replace("{head}", head) for k, v in yaml.safe_load(named.read_text())["runs"].items() if k in ("still", "learning", "fresh")}


def judged(ways: Path = WAYS) -> str:
    return yaml.safe_load(ways.read_text())["judged"]


def mean_of(per_seed: dict) -> dict:
    """{scene: the seeds' mean}."""
    ids = set.intersection(*(set(v) for v in per_seed.values()))
    return {sid: sum(v[sid] for v in per_seed.values()) / len(per_seed) for sid in sorted(ids)}


def ratio(here: dict, there: dict) -> dict:
    """Of two lists of savings, the first's mean over the second's, and its standard error (to first order)."""
    r = here["mean"] / there["mean"]
    return {"r": r, "se": abs(r) * math.hypot(here["se"] / here["mean"], there["se"] / there["mean"])}


def carried(ratios: list[float]) -> str:
    """H95-C's reading of the three rates' ratios."""
    least = min(ratios)
    return "持ち越す" if least >= CARRIES else "一部だけ持ち越す" if least >= PARTLY else "持ち越さない"


def line_of(sizes: list[float], values: list[float]) -> tuple[float, float]:
    """(a, b) of values = a + b log2(size), least squares."""
    x = [math.log2(s) for s in sizes]
    mx, my = sum(x) / len(x), sum(values) / len(values)
    b = sum((u - mx) * (v - my) for u, v in zip(x, values)) / sum((u - mx) ** 2 for u in x)
    return my - b * mx, b


def beyond(gains: dict, sizes: dict, line: tuple[float, float]) -> dict:
    """Of each scene, how far its gain is above the line at its size."""
    return {sid: g - (line[0] + line[1] * math.log2(sizes[sid])) for sid, g in gains.items()}


def adapted(st: dict) -> str:
    """H95-A's reading."""
    return "種類の違うシーンでは、学び続ける得が大きい" if st["mean"] > 2 * st["se"] else "小さい" if st["mean"] < -2 * st["se"] else "同じくらい"


def load(root: Path = E095) -> dict:
    """What is measured: {"files", "read": {rate: {arm: {seed: {scene: record}}}}, "base": {rate: {scene: record}}, "pictures": {...} or None}."""
    return {"files": {r: RR.load(r, root / "files") for r in RATES}, "read": {r: RR.load(r, root / "files", "decode") for r in RATES},
            "base": {r: scenes_of(root / "base" / f"lmb{r}" / "results.json", "scenes") for r in RATES}, "pictures": scenes_of(root / "quality" / "results.json", "scenes")}


def on_judged(per_seed: dict) -> dict:
    return {seed: {sid: v for sid, v in run.items() if sid in JUDGED} for seed, run in per_seed.items()}


def change(files: dict, arm: str, pictures: dict) -> dict:
    """{scene: (BD-rate in %, BD-PSNR in dB or None, whether the points make a curve)} of an arm's files against F0's of the same codec, the seeds averaged (as E094's: fcgs_rapid_rates.rates_of)."""
    out = {}
    for sid, p in pictures.items():
        sizes = lambda a, s: [RR.size(files[r][a][s][sid]) for r in RATES]                      # noqa: E731, B023
        got = [curve_change(sizes("F0", s), sizes(arm, s), [p[r]["psnr"] for r in RATES]) for s in SEEDS]
        db = [g[1] for g in got]
        out[sid] = (sum(g[0] for g in got) / len(got), None if None in db else sum(db) / len(db), got[0][2])
    return out


def marks(c: dict) -> str:
    return " | ".join("○" if c["criteria"][k] else "×" for k in ("1", "2", "3", "4"))


def seeds(c: dict) -> str:
    return " / ".join(signed(m, 3) for m in c["seed_means"].values())


def lines(got: dict, names: dict, which: str, dl3dv: dict, held: dict) -> list[str]:
    """`which`: the judged arm ("still" or "learning"); `dl3dv`: {rate: E094's files, complete}; `held`: E093's files of heldout100f, complete ({}: not there yet)."""
    files, there = got["files"], [r for r in RATES if RR.whole(got["files"][r], ("FM", which), set(SCENES))]
    ten = lambda per_seed: stats(list(mean_of(on_judged(per_seed)).values()))                   # noqa: E731
    out = [f"判定に使う10シーン：{'、'.join(JUDGED)}。判定する腕：{RR.NAMES[which]}、`{names[which]}`。", "", "### H95-T：頭 vs FM（同じ符号器で書いた実ファイルの、主な記号のバイト）", ""]
    if there:
        out += ["| λ | 10シーンの節約（%） | seedごとの平均 | fea | feq | geo | 1 | 2 | 3 | 4 | 読み | 13シーン（%） |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in there:
            c = criteria(on_judged(RR.savings(files[r], which)))
            parts = " | ".join(cell(ten(RR.savings(files[r], which, keys=(s,)))) for s in STREAMS)
            out.append(f"| {SHORT[r]} | {cell(c['stats'])} | {seeds(c)} | {parts} | {marks(c)} | **{c['verdict']}** | {cell(stats(list(mean_of(RR.savings(files[r], which)).values())))} |")
        out.append("")
    else:
        out += ["- まだない。", ""]
    out += ["### H95-C：DL3DVのtest（E094）での得に対する割合", ""]
    both = [r for r in there if r in dl3dv]
    if both:
        ratios = {r: ratio(ten(RR.savings(files[r], which)), stats(list(mean_of(RR.savings(dl3dv[r], which)).values()))) for r in both}
        out += ["- " + "、".join(f"λ{SHORT[r]}：r = {v['r']:.3f} ± {v['se']:.3f}" for r, v in ratios.items()) + "。"
                + (f"読み：**{carried([v['r'] for v in ratios.values()])}**。" if len(both) == len(RATES) else "読みは、3つのλがそろってから。"), ""]
    else:
        out += ["- まだない。", ""]
    out += ["### H95-S：学んだ読み方から始める learning vs 学んでいない頭から始める fresh（λ4e-4、実ファイルの主な記号）", ""]
    middle = files[MIDDLE]
    if RR.whole(middle, ("learning", "fresh"), set(SCENES)):
        c = criteria(on_judged(RR.savings(middle, "learning", "fresh")))
        out += ["| 10シーンの節約（%） | seedごとの平均 | 1 | 2 | 3 | 4 | 読み |", "|---|---|---|---|---|---|---|", f"| {cell(c['stats'])} | {seeds(c)} | {marks(c)} | **{c['verdict']}** |", ""]
        if RR.whole(middle, ("still",), set(SCENES)):
            out += ["- 記述：fresh vs still " + cell(ten(RR.savings(middle, "fresh", "still"))) + "%。", ""]
    else:
        out += ["- まだない。", ""]
    out += ["### H95-A：学び続ける得（learning vs still、λ4e-4、実ファイルの主な記号）は、同じ大きさのDL3DVのシーンより大きいか", ""]
    if held and RR.whole(middle, ("learning", "still"), set(SCENES)):
        sizes = lambda arms_: {sid: r["gaussians"] for sid, r in arms_["still"][SEEDS[0]].items()}              # noqa: E731
        dl, here = mean_of(RR.savings(held, "learning", "still")), mean_of(on_judged(RR.savings(middle, "learning", "still")))
        size = sizes(held)
        line = line_of([size[sid] for sid in dl], list(dl.values()))
        rest = stats(list(beyond(here, sizes(middle), line).values()))
        out += [f"- 10シーンの得 {cell(stats(list(here.values())))}%、heldout100fの得 {cell(stats(list(dl.values())))}%。heldout100fの直線：{signed(line[0], 3)} {signed(line[1], 3)} × log2(個数)。",
                f"- 直線からのずれ：{cell(rest)}ポイント。読み：**{adapted(rest)}**。", ""]
    else:
        out += ["- まだない。", ""]
    out += ["### H95-B：ファイル全体（`len(scene.bin)`、同じ符号器で書いたF0に対して）", ""]
    pictures = got["pictures"]
    if len(there) < len(RATES) or pictures is None or not all(RR.whole(files[r], ("F0",), set(SCENES)) for r in RATES):
        return out + ["- 3つのλと画質がそろってから。", ""]
    out += ["| シーン | " + " | ".join(f"λ{SHORT[r]}：PSNR、F0 → 頭（MiB）" for r in RATES) + " | FMのBD-rate（%） | 頭のBD-rate（%） |", "|---|" + "---|" * (len(RATES) + 2)]
    rate = {a: change(files, a, {sid: pictures[sid] for sid in SCENES}) for a in ("FM", which)}
    whole = {r: {a: {sid: sum(RR.size(files[r][a][s][sid]) for s in SEEDS) / len(SEEDS) for sid in SCENES} for a in ("F0", which)} for r in RATES}
    for sid in SCENES:
        cells = [f"{pictures[sid][r]['psnr']:.3f}、{whole[r]['F0'][sid] * 8 / MIB:.2f} → {whole[r][which][sid] * 8 / MIB:.2f}" for r in RATES]
        out.append(f"| {sid}{'（開発に使用）' if sid in SEEN else ''} | " + " | ".join(cells) + f" | {signed(rate['FM'][sid][0], 2)} | {signed(rate[which][sid][0], 2)} |")
    out.append("")
    for data, name in NAMES.items():
        ids = [sid for sid in SCENES if SCENES[sid] == data]
        out.append(f"- {name}（{len(ids)}シーン）のBD-rateの平均：頭 {signed(sum(rate[which][s][0] for s in ids) / len(ids), 2)}%、FM {signed(sum(rate['FM'][s][0] for s in ids) / len(ids), 2)}%。")
    st = stats([rate[which][sid][0] for sid in JUDGED])
    db = [rate[which][sid][1] for sid in JUDGED if rate[which][sid][1] is not None]
    word = "別の種類のシーンでも、ファイル全体がF0より小さい" if st["mean"] + 2 * st["se"] < 0 else "成り立たない"
    out.append(f"- 判定に使う10シーン：BD-rate {signed(st['mean'], 2)} ± {st['se']:.2f}%" + (f"、BD-PSNR {signed(sum(db) / len(db), 3)} dB" if db else "")
               + f"（3点が曲線にならないシーン：{sum(not rate[which][s][2] for s in JUDGED)}）。読み：**{word}**。")
    with_curve = {sid: rate[which][sid][0] for sid in JUDGED if rate[which][sid][2]}              # (added on 2026-12-28 after an outside review, before anything was measured; nothing is judged by it)
    reasons = {sid: why([pictures[sid][r]["psnr"] for r in RATES]) for sid in JUDGED if sid not in with_curve}
    say = {"order": "PSNRがλの順に並ばない", "narrow": "PSNRの幅が0.05 dBに足りない"}
    st = stats(list(with_curve.values())) if len(with_curve) > 1 else None
    out.append(f"  - 記述：BD-rateを出せた{len(with_curve)}シーンだけでは、" + (f"{signed(st['mean'], 2)} ± {st['se']:.2f}%" if st else "—") + "。代わりに3点の大きさの変化の平均を入れたシーン："
               + ("、".join(f"{sid}（{say[w]}）" for sid, w in reasons.items()) or "なし") + "。")
    out += ["  - 記述：λごとの、ファイル全体の変化（F0に対して、%）：" + "、".join(f"{SHORT[r]} " + cell(stats([100 * (whole[r][which][sid] / whole[r]["F0"][sid] - 1) for sid in JUDGED])) for r in RATES) + "。"]
    if all(got["base"][r] for r in RATES):
        own = {r: {sid: (sum(b["side"].values()) + main_bits(b)) / 8 for sid, b in got["base"][r].items()} for r in RATES}
        out += ["  - 記述：FCGS自身のファイル（FCGSの符号器）に対して、10シーンの平均（%）：" + "、".join(
            f"{SHORT[r]} F0 {signed(stats([100 * (whole[r]['F0'][sid] / own[r][sid] - 1) for sid in JUDGED])['mean'], 2)}、頭 {signed(stats([100 * (whole[r][which][sid] / own[r][sid] - 1) for sid in JUDGED])['mean'], 2)}"
            for r in RATES) + "。F0の値が、入れ物だけの得。"]
    out.append("- 並べて書く外の値（入力の3DGSが違う）：LocoMoco −9.39%（Mip-NeRF 360）、−10.35%（Tanks and Temples）。")
    return out + [""]


def block() -> str:
    head = ["### 集計（`python -m gsclab.analysis.fcgs_standard_rates` が自動生成。事前に固定した基準をそのまま当てる）", ""]
    got = load()
    if not WAYS.exists():
        return "\n".join([*head, "- E093の判定のあと、腕の名前が決まってから。", "", *RR.read_back(got["files"], got["read"])]) + "\n"
    names, which = arms(), judged()
    test = set(scenes_of(RR.E069 / f"lmb{MIDDLE}" / "F0" / "results.json", "test") or ())
    dl3dv = {r: v for r in RATES if test and RR.whole(v := RR.load(r), ("FM", which), test)}
    held = RR.load(MIDDLE, E093 / "rapid")
    held = held if all(len(held.get(a, {}).get(s, ())) == HELD for a in ("still", "learning") for s in SEEDS) else {}
    return "\n".join([*head, *lines(got, names, which, dl3dv, held), *RR.read_back(got["files"], got["read"])]) + "\n"


def main() -> int:
    if sys.argv[1:] == ["arms"]:
        print(json.dumps(arms()))
        return 0
    text = block()
    replace_block(NOTE, text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
