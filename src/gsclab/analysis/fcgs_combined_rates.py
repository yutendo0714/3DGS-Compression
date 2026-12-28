"""E094 (docs/experiments/E094_fcgs_combined_rates.md): the head that reads the decoded rows at FCGS's rates 1e-4, 4e-4 and 16e-4 on FCGS's own test list (100 scenes). Which head, and whether it
goes on learning while a scene is decoded: configs/fcgs/e094_scenes.yaml, as the note's addendum takes it from E093's verdict (`judged`: the arm that the three questions are read on).

  outputs/E069/test/lmb<rate>/F0/results.json                 FCGS itself: per scene and stream the coder's bits, and "side": positions, mask and hyperpriors, which
  outputs/E069/test/lmb<rate>/FM_seed<s>_80k/results.json     every arm writes alike; FM, the frozen model below the memory
  outputs/E094/stage2/lmb<rate>/seed<s>/results.json          gsclab.fcgs_final mode=scenes: FM once more (coded under the memory's name, "R") and the arms
  outputs/E094/quality/official/results.json                  gsclab.fcgs_rate_quality: the pictures (the same for every arm of a rate)
  outputs/E094/files/lmb<rate>/{encode,decode}/results.json   gsclab.fcgs_rate_files: seed 0's real files (len(scene.bin)), and whether another process read them back

H94-T, per rate: s_i = 100 (B_FM - B_head) / B_FM on the main symbols' coder's bits, the seeds averaged, E084-E092's criteria (fcgs_posterior_source.criteria).
H94-L: the scenes' differences of s_i between a rate and 4e-4; "the gain depends on the rate" if |mean| > 2 SE and >= 1 point.
H94-B: per scene the Bjontegaard rate against F0 of the whole file (side + main) over the three points (rd.bd_rate, pchip), a scene whose PSNR does not follow the
rates' order by its mean saving; the target is LocoMoco's -10.11 % on the same scenes.
Beside it (added on 2026-12-28 after an outside review, before anything of E094 was measured; nothing is judged by it): the same mean over the scenes that have a curve only, how many got the
substitute and why, and what the other cut of the symbols alone costs or saves (FM's coder's bits in E094's runs against E069's: E069 codes a stream's channels in one row after another, E094 the
channel groups and blocks of the head).

    python -m gsclab.analysis.fcgs_combined_rates            # the note's block
"""
import json
from pathlib import Path

import yaml

from ..paths import CONFIGS, OUTPUTS
from .baselines import NOTES, replace_block
from .fcgs_posterior_source import SEEDS, STREAMS, cell, criteria, stats
from .rd import bd_psnr, bd_rate

NOTE = NOTES / "E094_fcgs_combined_rates.md"
E069, E094 = OUTPUTS / "E069" / "test", OUTPUTS / "E094"
RATES, MIDDLE = ("0.0001", "0.0004", "0.0016"), "0.0004"       # from the finest to the coarsest
SHORT = {"0.0001": "1e-4", "0.0004": "4e-4", "0.0016": "16e-4"}
BASE = "R"                                                     # R has no head of its own: its bits are FM's
WAYS = CONFIGS / "fcgs" / "e094_scenes.yaml"
TARGET = -10.11                                                # LocoMoco, table 1, DL3DV-GS, against FCGS (%)
DEPENDS = 1.0                                                  # points
PAPER = {"uncompressed": 29.344, "0.0001": 29.178, "0.0016": 28.692}                   # LocoMoco, table 3: PSNR of 3DGS and of FCGS
OWN = {"uncompressed": 29.34, "0.0001": 29.26, "0.0004": 29.17, "0.0016": 28.86}       # FCGS's own paper, tables C and L (beside the check: a description, added on 2026-12-28)
CLOSE_DB = 0.10
MIB = 8 * 2 ** 20


def ways(path: Path = WAYS) -> dict:
    """{"judged": an arm's key, "arms": {key: name}}; as registered (E092's full head, still) until the addendum's file is written."""
    return yaml.safe_load(path.read_text()) if path.exists() else {"judged": "still", "arms": {"still": "EPADKGL.att"}}


ARMS = ways()["arms"]
HEAD, STILL = ARMS[ways()["judged"]], ARMS["still"]


def scenes_of(path: Path, key: str) -> dict | None:
    return json.loads(path.read_text())["fcgs"][key] if path.exists() else None


def main_bits(record: dict, kind: str = "coded", name: str | None = None, streams=STREAMS) -> float:
    """E069's records hold a number per stream and kind, E094's one per name."""
    return float(sum(record[s][kind] if name is None else record[s][kind][name] for s in streams))


def load(rate: str) -> dict:
    """What is there of a rate: {"F0", "FM": {seed}, "head": {seed}}, each {scene: record}."""
    fm = {s: scenes_of(E069 / f"lmb{rate}" / f"FM_seed{s}_80k" / "results.json", "test") for s in SEEDS}
    head = {s: scenes_of(E094 / "stage2" / f"lmb{rate}" / f"seed{s}" / "results.json", "scenes") for s in SEEDS}
    return {"F0": scenes_of(E069 / f"lmb{rate}" / "F0" / "results.json", "test"), "FM": {s: v for s, v in fm.items() if v}, "head": {s: v for s, v in head.items() if v}}


def complete(rate: dict) -> bool:
    return bool(rate["F0"]) and all(set(rate["head"].get(s, ())) == set(rate["F0"]) for s in SEEDS)


def checked(rate: dict) -> float:
    """FM is measured in both experiments, on the same symbols: the largest relative difference of its ideal bits."""
    worst = 0.0
    for seed, scenes in rate["head"].items():
        for sid, rec in scenes.items():
            a, b = main_bits(rec, "ideal", BASE), main_bits(rate["FM"][seed][sid], "ideal")
            assert all(rec[s]["rows"] == rate["FM"][seed][sid][s]["rows"] for s in STREAMS), (seed, sid)
            worst = max(worst, abs(a - b) / b)
    return worst


def savings(rate: dict, streams=STREAMS, kind: str = "coded", arm: str = HEAD, ref: str = BASE) -> dict:
    """{seed: {scene: s_i}} of an arm (the judged one) against another (FM)."""
    out = {}
    for seed, scenes in rate["head"].items():
        out[seed] = {sid: 100.0 * (1 - main_bits(r, kind, arm, streams) / main_bits(r, kind, ref, streams)) for sid, r in scenes.items() if main_bits(r, kind, ref, streams) > 0}
    return out


def averaged(per_seed: dict) -> dict:
    scenes = set.intersection(*(set(v) for v in per_seed.values()))
    return {sid: sum(v[sid] for v in per_seed.values()) / len(per_seed) for sid in sorted(scenes)}


def files(rate: dict, seed: int) -> dict:
    """{arm: {scene: the whole file's bits}}: what all share, and the arm's main symbols."""
    side = {sid: sum(r["side"].values()) for sid, r in rate["F0"].items()}
    return {"F0": {sid: side[sid] + main_bits(r) for sid, r in rate["F0"].items()}, "FM": {sid: side[sid] + main_bits(r) for sid, r in rate["FM"][seed].items()},
            "head": {sid: side[sid] + main_bits(r, "coded", HEAD) for sid, r in rate["head"][seed].items()}}


def why(psnr: list[float]) -> str:
    """Why three points make no curve: "order" (the PSNR does not follow the rates), "narrow" (rd.bd_rate finds too little of it), or "" where they do."""
    return "order" if not psnr[0] > psnr[1] > psnr[2] else "narrow" if psnr[0] - psnr[2] < 0.05 else ""


def curve_change(reference: list[float], test: list[float], psnr: list[float]) -> tuple[float, float | None, bool]:
    """(the change of the size at the same quality in %, that of the PSNR at the same size in dB, whether the points make a curve) from the finest rate to the coarsest."""
    ordered = psnr[0] > psnr[1] > psnr[2]
    bd = bd_rate(reference, psnr, test, psnr) if ordered else None
    if bd is None:
        return 100.0 * (sum(b / a for a, b in zip(reference, test)) / len(test) - 1), None, False
    return bd, bd_psnr(reference, psnr, test, psnr), True


def curves(rates: dict, pictures: dict, arm: str) -> dict:
    """Per scene the change against F0, the seeds averaged: {"rate": [..], "psnr": [..], "without_curve": n, "apart": n}: a scene whose two curves share no size has no change of the PSNR ("apart").
    "defined": the rates of the scenes that have a curve; "order", "narrow": how many got the mean of the three changes instead, by reason."""
    ids, out = sorted(rates[MIDDLE]["F0"]), {"rate": [], "psnr": [], "without_curve": 0, "apart": 0, "defined": [], "order": 0, "narrow": 0}
    per_seed = {s: {r: files(rates[r], s) for r in RATES} for s in SEEDS}
    for sid in ids:
        psnr = [pictures[sid][r]["psnr"] for r in RATES]
        got = [curve_change([f[r]["F0"][sid] for r in RATES], [f[r][arm][sid] for r in RATES], psnr) for f in per_seed.values()]
        out["rate"].append(sum(g[0] for g in got) / len(got))
        if got[0][2] and all(g[1] is not None for g in got):
            out["psnr"].append(sum(g[1] for g in got) / len(got))
        out["without_curve"] += not got[0][2]
        assert (why(psnr) == "") == got[0][2], (sid, psnr)
        if got[0][2]:
            out["defined"].append(out["rate"][-1])
        else:
            out[why(psnr)] += 1
        out["apart"] += got[0][2] and any(g[1] is None for g in got)
    return out


def cut_change(rate: dict, streams=STREAMS) -> dict:
    """{seed: {scene: %}}: FM's coder's bits in E094's run over E069's for the same symbols and the same model: what the other cut of the symbols alone does."""
    return {seed: {sid: 100.0 * (main_bits(r, "coded", BASE, streams) / main_bits(rate["FM"][seed][sid], "coded", None, streams) - 1) for sid, r in scenes.items()
                   if main_bits(rate["FM"][seed][sid], "coded", None, streams) > 0} for seed, scenes in rate["head"].items()}


def defined_line(name: str, c: dict) -> str:
    """The same scenes' rates without the substitutes."""
    st = f"{signed(stats(c['defined'])['mean'], 2)} ± {stats(c['defined'])['se']:.2f}%" if c["defined"] else "—"
    return (f"  - 記述：BD-rateを出せた{len(c['defined'])}シーンだけでは、{name} vs F0 {st}。代わりに3点の大きさの変化の平均を入れたシーン：PSNRがλの順に並ばない{c['order']}、"
            f"PSNRの幅が0.05 dBに足りない{c['narrow']}。")


def signed(x: float, digits: int) -> str:
    return f"{x:+.{digits}f}".replace("-", "−")


def reading(st: dict) -> str:
    if st["mean"] + 2 * st["se"] < TARGET:
        return "LocoMocoが同じ100シーンで報告する値を超える"
    return "並ぶ" if st["mean"] < TARGET else "届かない"


def lines(rates: dict, pictures: dict | None) -> list[str]:
    there = [r for r in RATES if complete(rates[r])]
    out = ["### H94-T：頭 vs FM（主な記号の実バイト、100シーン）", ""]
    if not there:
        return out + ["- まだない。", ""]
    out += ["| λ | シーンごとの節約（%） | seedごとの平均 | fea | feq | geo | 1 | 2 | 3 | 4 | 読み |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in there:
        c = criteria(savings(rates[r]))
        marks = ["○" if c["criteria"][k] else "×" for k in ("1", "2", "3", "4")]
        means = " / ".join(f"{m:+.3f}" for m in c["seed_means"].values()).replace("-", "−")
        parts = [cell(stats(list(averaged(savings(rates[r], (s,))).values()))) for s in STREAMS]
        out.append(f"| {SHORT[r]} | {cell(c['stats'])} | {means} | " + " | ".join(parts + marks) + f" | **{c['verdict']}** |")
    out += ["", f"- 判定する腕：`{HEAD}`。FMの理想のビットは、E069の記録と、相対で最大{max(checked(rates[r]) for r in there):.1e}の差。", ""]
    out += ["同じFM・同じ記号の、符号の区切り方だけの差（E094のrunの実ビット / E069の記録の実ビット − 1、%。記述だけ。H94-Bの総量は、F0とFMにE069の記録を使う）：", "", "| λ | 主な記号 | fea | feq | geo |",
            "|---|---|---|---|---|"]
    out += [f"| {SHORT[r]} | " + " | ".join(cell(stats(list(averaged(cut_change(rates[r], ss)).values()))) for ss in (STREAMS, *((s,) for s in STREAMS))) + " |" for r in there] + [""]
    if HEAD != STILL:
        out += ["復号しながらの学びの分（学ばない同じ頭に対する、シーンごとの節約、%。記述だけ）：", "", "| λ | 主な記号 | fea | feq | geo |", "|---|---|---|---|---|"]
        out += [f"| {SHORT[r]} | " + " | ".join(cell(stats(list(averaged(savings(rates[r], ss, ref=STILL)).values()))) for ss in (STREAMS, *((s,) for s in STREAMS))) + " |" for r in there] + [""]
    if MIDDLE in there and len(there) > 1:
        out += ["### H94-L：得は、レートで変わるか（λ4e-4との、シーンごとの差。ポイント）", "", "| λ | 主な記号 | fea | feq | geo | 読み |", "|---|---|---|---|---|---|"]
        for r in there:
            if r == MIDDLE:
                continue
            cells = []
            for ss in (STREAMS, *((s,) for s in STREAMS)):
                a, b = averaged(savings(rates[r], ss)), averaged(savings(rates[MIDDLE], ss))
                cells.append(stats([a[sid] - b[sid] for sid in a if sid in b]))
            whole = cells[0]
            word = "得はレートで変わる" if abs(whole["mean"]) > 2 * whole["se"] and abs(whole["mean"]) >= DEPENDS else "ほぼ同じ"
            out.append(f"| {SHORT[r]} | " + " | ".join(cell(c) for c in cells) + f" | **{word}** |")
        out.append("")
    out += ["### H94-B：ファイル全体（F0に対して）", ""]
    if len(there) < len(RATES) or pictures is None:
        return out + ["- 3つのλと画質がそろってから。", ""]
    n = len(pictures)
    out += ["| λ | PSNR | SSIM | LPIPS | F0（MiB/シーン） | FM | 頭 | FM vs F0（%） | 頭 vs F0（%） |", "|---|---|---|---|---|---|---|---|---|"]
    for r in RATES:
        q = {k: sum(p[r][k] for p in pictures.values()) / n for k in ("psnr", "ssim", "lpips")}
        per = {s: files(rates[r], s) for s in SEEDS}
        size = {a: sum(sum(f[a].values()) for f in per.values()) / len(per) / n / MIB for a in ("F0", "FM", "head")}
        change = {a: stats([sum(100.0 * (f[a][sid] / f["F0"][sid] - 1) for f in per.values()) / len(per) for sid in pictures]) for a in ("FM", "head")}
        out.append(f"| {SHORT[r]} | {q['psnr']:.3f} | {q['ssim']:.4f} | {q['lpips']:.4f} | {size['F0']:.2f} | {size['FM']:.2f} | {size['head']:.2f} | "
                   + " | ".join(f"{signed(c['mean'], 2)} ± {c['se']:.2f}" for c in change.values()) + " |")
    out.append("")
    for arm, name in (("FM", "FM"), ("head", "頭")):
        c = curves(rates, pictures, arm)
        a, b = stats(c["rate"]), stats(c["psnr"])
        out.append(f"- {name} vs F0：BD-rate {signed(a['mean'], 2)} ± {a['se']:.2f}%、BD-PSNR {signed(b['mean'], 3)} ± {b['se']:.3f} dB"
                   f"（3点が曲線にならないシーン：{c['without_curve']}{'、大きさの範囲が重ならずBD-PSNRを出せないシーン：%d' % c['apart'] if c['apart'] else ''}）。" + (f"読み：**{reading(a)}**（LocoMocoの表1は{signed(TARGET, 2)}%）。" if arm == "head" else ""))
        out.append(defined_line(name, c))
    raw = {k: sum(p[k]["psnr"] for p in pictures.values()) / n for k in PAPER}
    gaps = {k: raw[k] - PAPER[k] for k in PAPER}
    word = "再現した" if all(abs(g) <= CLOSE_DB for g in gaps.values()) else "0.10 dBを超える差がある"
    label = {"uncompressed": "圧縮なし", **{r: f"FCGS {SHORT[r]}" for r in RATES}}
    out.append("- 画質の道の確かめ（LocoMocoの表3のPSNRとの差）：" + "、".join(f"{label[k]} {signed(g, 3)} dB" for k, g in gaps.items()) + f"。**{word}**。")
    if all("psnr_channels" in p[k] for p in pictures.values() for k in PAPER):                    # (FCGS's validation script averages the three colours' own PSNR)
        by_colour = {k: sum(p[k]["psnr_channels"] for p in pictures.values()) / n - PAPER[k] for k in PAPER}
        out.append("  - 色ごとのPSNRを平均する形（FCGSの検証スクリプト）では：" + "、".join(f"{label[k]} {signed(g, 3)} dB" for k, g in by_colour.items()) + "（記述）。")
    own = {k: sum(p[k]["psnr"] for p in pictures.values()) / n - OWN[k] for k in OWN}
    out.append("  - FCGSの論文自身の表（付録の表CとL、小数2桁）との差は：" + "、".join(f"{label[k]} {signed(g, 3)} dB" for k, g in own.items()) + "（記述）。")
    return out + [""]


def real(rate: str) -> dict:
    """The real files of a rate: {"encode", "decode"}, each {scene: record} (None: not there)."""
    return {m: scenes_of(E094 / "files" / f"lmb{rate}" / m / "results.json", "scenes") for m in ("encode", "decode")}


def file_lines(rates: dict, written: dict) -> list[str]:
    """The files beside what the tables above count for the same symbols (the shared streams and FCGS's coder's bits)."""
    there = [r for r in RATES if written[r]["encode"] and rates[r]["F0"] and rates[r]["head"].get(0)]
    out = ["### 実ファイル（速い符号器、seed 0の判定する腕、`len(scene.bin)`）", ""]
    if not there:
        return out + ["- まだない。", ""]
    out += ["| λ | シーン | 実ファイル（MiB/シーン） | 上の表の数え方（MiB/シーン） | 差（%） | F0（上の数え方）に対して（%） | 別のプロセスで全部一致 | FCGSの記号と一致 |", "|---|---|---|---|---|---|---|---|"]
    for r in there:
        enc, dec, counted = written[r]["encode"], written[r]["decode"] or {}, files(rates[r], 0)
        ids = sorted(set(enc) & set(counted["head"]))
        a, b = sum(enc[i]["bytes"] for i in ids) / len(ids) / 2 ** 20, sum(counted["head"][i] for i in ids) / len(ids) / MIB
        change = stats([100.0 * (8 * enc[i]["bytes"] / counted["F0"][i] - 1) for i in ids])
        same = [f"{sum(bool(dec[i][k]) for i in ids if i in dec)}/{len(ids)}" for k in ("all_equal", "fcgs_equal")]
        assert all(sum(v for k, v in enc[i]["ledger"].items() if k != "total") == enc[i]["bytes"] for i in ids), r
        out.append(f"| {SHORT[r]} | {len(ids)} | {a:.2f} | {b:.2f} | {signed(100 * (a / b - 1), 2)} | {signed(change['mean'], 2)} ± {change['se']:.2f} | " + " | ".join(same) + " |")
    return out + [""]


def block() -> str:
    pictures = scenes_of(E094 / "quality" / "official" / "results.json", "scenes")
    head = ["### 集計（`python -m gsclab.analysis.fcgs_combined_rates` が自動生成。事前に固定した基準をそのまま当てる）", ""]
    rates = {r: load(r) for r in RATES}
    return "\n".join(head + lines(rates, pictures) + file_lines(rates, {r: real(r) for r in RATES})) + "\n"


def main() -> int:
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
