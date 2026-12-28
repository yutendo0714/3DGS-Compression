"""E095 (docs/experiments/E095_fcgs_standard_scenes.md): the head trained on DL3DV's scenes, on the 13 standard scenes of 3DGS compression (3DGS's public models), at FCGS's rates 1e-4, 4e-4, 16e-4.
Judged on the ten scenes that no development has seen (JUDGED); the tables also give all 13.

  outputs/E095/base/lmb<rate>/results.json               gsclab.fcgs_base_bits: FCGS itself, its coder's bits per stream, and "side": positions, mask, hyperpriors, which every arm writes alike
  outputs/E095/scenes/lmb<rate>/seed<s>/results.json     gsclab.fcgs_final mode=scenes: FM (coded under the memory's name, "R"), still, learning
  outputs/E095/fresh/seed<s>/results.json                the untaught head at 4e-4
  outputs/E095/quality/results.json                      gsclab.fcgs_rate_quality: the pictures (the same for every arm of a rate)
  outputs/E095/files/lmb<rate>/{encode,decode}/results.json   gsclab.fcgs_rate_files: real files of FILES
  outputs/E094/stage2/lmb<rate>/seed<s>/results.json     the same arm on FCGS's own test list (H95-C)
  outputs/E093/scenes/seed<s>/results.json               learning beside still on heldout100f (H95-A's line over the scenes' sizes)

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
from .baselines import NOTES, replace_block
from .fcgs_combined_rates import BASE, MIB, MIDDLE, RATES, SHORT, WAYS, curve_change, main_bits, scenes_of, signed, why
from .fcgs_posterior_source import SEEDS, STREAMS, cell, criteria, stats

NOTE = NOTES / "E095_fcgs_standard_scenes.md"
E093, E094, E095 = (OUTPUTS / e for e in ("E093", "E094", "E095"))
SEEN = ("counter", "kitchen", "bonsai")                        # development has used them
JUDGED = tuple(s for s in SCENES if s not in SEEN)
FILES = ("room", "train", "playroom")
NAMES = {"mipnerf360": "Mip-NeRF 360", "tandt": "Tanks and Temples", "blending": "Deep Blending"}
CARRIES, PARTLY = 2 / 3, 1 / 3                                  # H95-C's lines, of the gain on DL3DV's test list


def arms(ways: Path = WAYS, named: Path = CONFIGS / "fcgs" / "e093_scenes.yaml") -> dict:
    """{"still", "learning", "fresh"}: E093's names with the head that E094 measures."""
    head = yaml.safe_load(ways.read_text())["head"]
    return {k: v.replace("{head}", head) for k, v in yaml.safe_load(named.read_text())["runs"].items() if k in ("still", "learning", "fresh")}


def judged(ways: Path = WAYS) -> str:
    return yaml.safe_load(ways.read_text())["judged"]


def saving(rec: dict, arm: str, ref: str, streams=STREAMS) -> float:
    return 100.0 * (1.0 - main_bits(rec, "coded", arm, streams) / main_bits(rec, "coded", ref, streams))


def savings(per_seed: dict, arm: str, ref: str, scenes=None, streams=STREAMS) -> dict:
    """{seed: {scene: %}}: what `arm` takes off `ref`'s coder's bits."""
    return {seed: {sid: saving(r, arm, ref, streams) for sid, r in run.items() if (scenes is None or sid in scenes) and main_bits(r, "coded", ref, streams) > 0} for seed, run in per_seed.items()}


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
    """What is measured: {"base": {rate: {scene: record}}, "scenes": {rate: {seed: ...}}, "fresh": {seed: ...}, "pictures": {...} or None}."""
    per = lambda folder: {s: v for s in SEEDS if (v := scenes_of(folder / f"seed{s}" / "results.json", "scenes"))}      # noqa: E731
    return {"base": {r: scenes_of(root / "base" / f"lmb{r}" / "results.json", "scenes") for r in RATES}, "scenes": {r: per(root / "scenes" / f"lmb{r}") for r in RATES},
            "fresh": per(root / "fresh"), "pictures": scenes_of(root / "quality" / "results.json", "scenes")}


def with_fresh(runs: dict, fresh: dict, name: str) -> dict:
    """The runs at the middle rate with the untaught head's bits beside the other arms' (the same rows, the same FM)."""
    out = {}
    for seed in runs:
        if seed not in fresh:
            continue
        out[seed] = {}
        for sid, rec in runs[seed].items():
            if sid not in fresh[seed]:
                continue
            other = fresh[seed][sid]
            for s in STREAMS:
                assert other[s]["rows"] == rec[s]["rows"] and abs(other[s]["ideal"]["FM"] - rec[s]["ideal"]["FM"]) <= 1e-6 * rec[s]["ideal"]["FM"], (seed, sid, s)
            out[seed][sid] = {**rec, **{s: {**rec[s], "coded": {**rec[s]["coded"], name: other[s]["coded"][name]}} for s in STREAMS}}
    return out


def whole(base: dict, runs: dict, arm: str) -> dict:
    """{scene: the whole file's bits}, the seeds averaged: what all share and the arm's main symbols."""
    return {sid: sum(b["side"].values()) + sum(main_bits(run[sid], "coded", arm) for run in runs.values()) / len(runs) for sid, b in base.items()}


def change(got: dict, arm: str) -> dict:
    """{scene: (BD-rate in %, BD-PSNR in dB or None, whether the points make a curve)} of the whole file against FCGS's own."""
    files = {r: whole(got["base"][r], got["scenes"][r], arm) for r in RATES}
    own = {r: {sid: sum(b["side"].values()) + main_bits(b) for sid, b in got["base"][r].items()} for r in RATES}
    return {sid: curve_change([own[r][sid] for r in RATES], [files[r][sid] for r in RATES], [got["pictures"][sid][r]["psnr"] for r in RATES]) for sid in own[MIDDLE]}


def marks(c: dict) -> str:
    return " | ".join("○" if c["criteria"][k] else "×" for k in ("1", "2", "3", "4"))


def seeds(c: dict) -> str:
    return " / ".join(signed(m, 3) for m in c["seed_means"].values())


def lines(got: dict, names: dict, which: str, dl3dv: dict, held: dict) -> list[str]:
    """`dl3dv`: {rate: {seed: records}} of E094's judged arm; `held`: {seed: records} of E093 on heldout100f."""
    head, there = names[which], [r for r in RATES if len(got["scenes"][r]) == len(SEEDS)]
    out = [f"判定に使う10シーン：{'、'.join(JUDGED)}。判定する腕：`{head}`。", "", "### H95-T：頭 vs FM（主な記号の実バイト）", ""]
    if there:
        out += ["| λ | 10シーンの節約（%） | seedごとの平均 | fea | feq | geo | 1 | 2 | 3 | 4 | 読み | 13シーン（%） |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in there:
            c = criteria(savings(got["scenes"][r], head, BASE, JUDGED))
            parts = " | ".join(cell(stats(list(mean_of(savings(got["scenes"][r], head, BASE, JUDGED, (s,))).values()))) for s in STREAMS)
            out.append(f"| {SHORT[r]} | {cell(c['stats'])} | {seeds(c)} | {parts} | {marks(c)} | **{c['verdict']}** | {cell(stats(list(mean_of(savings(got['scenes'][r], head, BASE)).values())))} |")
        out.append("")
    else:
        out += ["- まだない。", ""]
    out += ["### H95-C：DL3DVのtest（E094）での得に対する割合", ""]
    both = [r for r in there if len(dl3dv.get(r, {})) == len(SEEDS)]
    if both:
        ratios = {r: ratio(stats(list(mean_of(savings(got["scenes"][r], head, BASE, JUDGED)).values())), stats(list(mean_of(savings(dl3dv[r], head, BASE)).values()))) for r in both}
        out += ["- " + "、".join(f"λ{SHORT[r]}：r = {v['r']:.3f} ± {v['se']:.3f}" for r, v in ratios.items()) + "。"
                + (f"読み：**{carried([v['r'] for v in ratios.values()])}**。" if len(both) == len(RATES) else "読みは、3つのλがそろってから。"), ""]
    else:
        out += ["- まだない。", ""]
    out += ["### H95-S：学んだ読み方から始める learning vs 学んでいない頭から始める fresh（λ4e-4）", ""]
    mixed = with_fresh(got["scenes"][MIDDLE], got["fresh"], names["fresh"])
    if len(mixed) == len(SEEDS):
        c = criteria(savings(mixed, names["learning"], names["fresh"], JUDGED))
        out += ["| 10シーンの節約（%） | seedごとの平均 | 1 | 2 | 3 | 4 | 読み |", "|---|---|---|---|---|---|---|", f"| {cell(c['stats'])} | {seeds(c)} | {marks(c)} | **{c['verdict']}** |", "",
                "- 記述：fresh vs still " + cell(stats(list(mean_of(savings(mixed, names["fresh"], names["still"], JUDGED)).values()))) + "%。", ""]
    else:
        out += ["- まだない。", ""]
    out += ["### H95-A：学び続ける得（learning vs still、λ4e-4）は、同じ大きさのDL3DVのシーンより大きいか", ""]
    if MIDDLE in there and len(held) == len(SEEDS):
        dl = mean_of(savings(held, names["learning"], names["still"]))
        size = {sid: r["gaussians"] for sid, r in next(iter(held.values())).items()}
        line = line_of([size[sid] for sid in dl], list(dl.values()))
        here = mean_of(savings(got["scenes"][MIDDLE], names["learning"], names["still"], JUDGED))
        n = {sid: r["gaussians"] for sid, r in next(iter(got["scenes"][MIDDLE].values())).items()}
        rest = stats(list(beyond(here, n, line).values()))
        out += [f"- 10シーンの得 {cell(stats(list(here.values())))}%、heldout100fの得 {cell(stats(list(dl.values())))}%。heldout100fの直線：{signed(line[0], 3)} {signed(line[1], 3)} × log2(個数)。",
                f"- 直線からのずれ：{cell(rest)}ポイント。読み：**{adapted(rest)}**。", ""]
    else:
        out += ["- まだない。", ""]
    out += ["### H95-B：ファイル全体（F0に対して）", ""]
    if len(there) < len(RATES) or got["pictures"] is None or any(got["base"][r] is None for r in RATES):
        return out + ["- 3つのλと画質がそろってから。", ""]
    out += ["| シーン | " + " | ".join(f"λ{SHORT[r]}：PSNR、F0 → 頭（MiB）" for r in RATES) + " | FMのBD-rate（%） | 頭のBD-rate（%） |", "|---|" + "---|" * (len(RATES) + 2)]
    rate = {a: change(got, a) for a in (BASE, head)}
    files = {r: whole(got["base"][r], got["scenes"][r], head) for r in RATES}
    for sid in SCENES:
        cells = [f"{got['pictures'][sid][r]['psnr']:.3f}、{(sum(got['base'][r][sid]['side'].values()) + main_bits(got['base'][r][sid])) / MIB:.2f} → {files[r][sid] / MIB:.2f}" for r in RATES]
        out.append(f"| {sid}{'（開発に使用）' if sid in SEEN else ''} | " + " | ".join(cells) + f" | {signed(rate[BASE][sid][0], 2)} | {signed(rate[head][sid][0], 2)} |")
    out.append("")
    for data, name in NAMES.items():
        ids = [sid for sid in SCENES if SCENES[sid] == data]
        out.append(f"- {name}（{len(ids)}シーン）のBD-rateの平均：頭 {signed(sum(rate[head][s][0] for s in ids) / len(ids), 2)}%、FM {signed(sum(rate[BASE][s][0] for s in ids) / len(ids), 2)}%。")
    st = stats([rate[head][sid][0] for sid in JUDGED])
    db = [rate[head][sid][1] for sid in JUDGED if rate[head][sid][1] is not None]
    word = "別の種類のシーンでも、ファイル全体がF0より小さい" if st["mean"] + 2 * st["se"] < 0 else "成り立たない"
    out.append(f"- 判定に使う10シーン：BD-rate {signed(st['mean'], 2)} ± {st['se']:.2f}%" + (f"、BD-PSNR {signed(sum(db) / len(db), 3)} dB" if db else "")
               + f"（3点が曲線にならないシーン：{sum(not rate[head][s][2] for s in JUDGED)}）。読み：**{word}**。")
    with_curve = {sid: rate[head][sid][0] for sid in JUDGED if rate[head][sid][2]}                # (added on 2026-12-28 after an outside review, before anything was measured; nothing is judged by it)
    reasons = {sid: why([got["pictures"][sid][r]["psnr"] for r in RATES]) for sid in JUDGED if sid not in with_curve}
    say = {"order": "PSNRがλの順に並ばない", "narrow": "PSNRの幅が0.05 dBに足りない"}
    st = stats(list(with_curve.values())) if len(with_curve) > 1 else None
    out.append(f"  - 記述：BD-rateを出せた{len(with_curve)}シーンだけでは、" + (f"{signed(st['mean'], 2)} ± {st['se']:.2f}%" if st else "—") + "。代わりに3点の大きさの変化の平均を入れたシーン："
               + ("、".join(f"{sid}（{say[w]}）" for sid, w in reasons.items()) or "なし") + "。")
    out += ["  - 記述：λごとの、ファイル全体の変化（F0に対して、%）：" + "、".join(
        f"{SHORT[r]} " + cell(stats([100 * (files[r][sid] / (sum(got["base"][r][sid]["side"].values()) + main_bits(got["base"][r][sid])) - 1) for sid in JUDGED])) for r in RATES) + "。"]
    out.append("- 並べて書く外の値（入力の3DGSが違う）：LocoMoco −9.39%（Mip-NeRF 360）、−10.35%（Tanks and Temples）。")
    return out + [""]


def file_lines(got: dict, names: dict, which: str, root: Path = E095) -> list[str]:
    """The real files beside what the tables count for the same symbols."""
    out = ["### 実ファイル（速い符号器、seed 0の判定する腕、`len(scene.bin)`）", ""]
    rows = []
    for r in RATES:
        enc, dec = (scenes_of(root / "files" / f"lmb{r}" / m / "results.json", "scenes") for m in ("encode", "decode"))
        run = got["scenes"][r].get(0)
        if not enc or run is None or got["base"][r] is None:
            continue
        for sid, rec in enc.items():
            counted = (sum(got["base"][r][sid]["side"].values()) + main_bits(run[sid], "coded", names[which])) / 8
            same = "—" if not dec or sid not in dec else "はい" if dec[sid]["all_equal"] and dec[sid]["fcgs_equal"] else "**いいえ**"
            rows.append(f"| {SHORT[r]} | {sid} | {rec['bytes']:,} | {counted:,.0f} | {signed(100 * (rec['bytes'] / counted - 1), 2)} | {same} |")
    return out + (["| λ | シーン | 実ファイル（バイト） | 上の数え方（バイト） | 差（%） | 別のプロセスで全部一致（FCGSの記号とも） |", "|---|---|---|---|---|---|", *rows, ""] if rows else ["- まだない。", ""])


def block() -> str:
    head = ["### 集計（`python -m gsclab.analysis.fcgs_standard_rates` が自動生成。事前に固定した基準をそのまま当てる）", ""]
    if not WAYS.exists():
        return "\n".join(head + ["- E093の判定のあと、腕の名前が決まってから。", ""]) + "\n"
    names, which, got = arms(), judged(), load()
    dl3dv = {r: {s: v for s in SEEDS if (v := scenes_of(E094 / "stage2" / f"lmb{r}" / f"seed{s}" / "results.json", "scenes"))} for r in RATES}
    held = {s: v for s in SEEDS if (v := scenes_of(E093 / "scenes" / f"seed{s}" / "results.json", "scenes"))}
    if names["still"] not in next((next(iter(v.values()))["fea"]["coded"] for v in held.values()), {}):
        held = {}                                               # (H93-H failed: heldout100f was measured with another head; the reading is then written by hand)
    return "\n".join(head + lines(got, names, which, dl3dv, held) + file_lines(got, names, which)) + "\n"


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
