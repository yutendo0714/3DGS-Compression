"""E094 (docs/experiments/E094_fcgs_combined_rates.md) on real files alone: every arm writes every scene with one codec (gsclab.fcgs_rapid, through gsclab.fcgs_rate_files with codec=rapid), so an arm's
size is len(scene.bin) and two arms differ by the probabilities and by nothing else.

  outputs/E094/rapid/lmb<rate>/<F0 | FM_seed<s> | still_seed<s> | learning_seed<s>>/encode/results.json     the files: per scene the bytes and their ledger
  .../decode/results.json                                                                                    whether another process read them back
  outputs/E069/test/lmb<rate>/F0/results.json                                                                the same symbols in FCGS's own files (its coder, its cut): the codec's own share
  outputs/E094/quality/official/results.json                                                                 the pictures (the same for every arm of a rate)

The questions, their criteria and the judged arm are gsclab.analysis.fcgs_combined_rates' (H94-T, H94-L, H94-B); what is new is what they are asked of:
H94-T, H94-L: the bytes of the main symbols, fea, feq and geo, with what a file spends on them beside their codes (the symbols given one by one, the tables' ranges, the lanes' last states);
H94-B: the whole file against FCGS's released networks (F0) in a file of the same kind. Against FCGS's own files it stands beside, as a description: that number holds the codec's merit too.

    python -m gsclab.analysis.fcgs_rapid_rates            # the note's block
"""
from __future__ import annotations

from pathlib import Path

from .baselines import replace_block
from .fcgs_combined_rates import DEPENDS, E069, E094, MIB, MIDDLE, NOTE, RATES, SHORT, curve_change, reading, scenes_of, signed, ways
from .fcgs_posterior_source import SEEDS, STREAMS, cell, criteria, stats

RAPID = E094 / "rapid"
MAIN = (*STREAMS, "apart", "ranges", "lanes")
NAMES = {"F0": "F0", "FM": "FM", "still": "学ばない頭（`still`）", "learning": "学び続ける頭（`learning`）", "fresh": "学んでいない頭から学ぶ（`fresh`）"}          # (`fresh`: E093's and E095's, not E094's)


def load(rate: str, root: Path = RAPID, mode: str = "encode") -> dict:
    """{arm: {seed: {scene: record}}} of what is there (F0 has one network: it stands under each seed). E093, E095 and E096 keep their files in folders of the same kind."""
    folder = lambda arm, s: root / f"lmb{rate}" / (arm if arm == "F0" else f"{arm}_seed{s}") / mode / "results.json"          # noqa: E731
    got = {arm: {s: scenes_of(folder(arm, s), "scenes") for s in SEEDS} for arm in NAMES}
    return {arm: {s: v for s, v in per.items() if v} for arm, per in got.items() if any(per.values())}


def size(rec: dict, keys: tuple | None = None) -> int:
    """Bytes of a file, or of the ledger's entries `keys`."""
    ledger = rec["ledger"]
    assert sum(v for k, v in ledger.items() if k != "total") == ledger["total"] == rec["bytes"], rec["bytes"]
    return rec["bytes"] if keys is None else sum(ledger[k] for k in keys)


def savings(rate: dict, arm: str, ref: str = "FM", keys: tuple | None = MAIN) -> dict:
    """{seed: {scene: 100 (B_ref - B_arm) / B_ref}}."""
    return {s: {sid: 100.0 * (1 - size(r, keys) / size(rate[ref][s][sid], keys)) for sid, r in scenes.items() if size(rate[ref][s][sid], keys)} for s, scenes in rate[arm].items() if s in rate.get(ref, {})}


def averaged(per_seed: dict) -> dict:
    scenes = set.intersection(*(set(v) for v in per_seed.values()))
    return {sid: sum(v[sid] for v in per_seed.values()) / len(per_seed) for sid in sorted(scenes)}


def whole(rate: dict, arms: tuple, scenes: set) -> bool:
    return all(set(rate.get(a, {}).get(s, ())) >= scenes for a in arms for s in SEEDS)


def rates_of(sizes: dict, reference: dict, pictures: dict) -> dict:
    """Per scene the change against `reference` over the three rates, the seeds averaged: {"rate", "psnr", "without_curve"}. `sizes`, `reference`: {rate: {seed: {scene: bytes}}}."""
    out = {"rate": [], "psnr": [], "without_curve": 0}
    for sid, p in sorted(pictures.items()):
        psnr = [p[r]["psnr"] for r in RATES]
        got = [curve_change([reference[r][s][sid] for r in RATES], [sizes[r][s][sid] for r in RATES], psnr) for s in SEEDS]
        out["rate"].append(sum(g[0] for g in got) / len(got))
        if all(g[1] is not None for g in got):
            out["psnr"].append(sum(g[1] for g in got) / len(got))
        out["without_curve"] += not got[0][2]
    return out


def asked(rates: dict, scenes: set, judged: str) -> list[str]:
    """H94-T and H94-L."""
    there = [r for r in RATES if whole(rates[r], ("FM", judged), scenes)]
    out = [f"### H94-T：頭 vs FM（同じ符号器で書いた実ファイルの、主な記号のバイト、{len(scenes)}シーン）", ""]
    if not there:
        return [*out, "- まだない。", ""]
    out += ["| λ | シーンごとの節約（%） | seedごとの平均 | fea | feq | geo | 1 | 2 | 3 | 4 | 読み |", "|---" * 11 + "|"]
    for r in there:
        c = criteria(savings(rates[r], judged))
        marks = ["○" if c["criteria"][k] else "×" for k in ("1", "2", "3", "4")]
        means = " / ".join(signed(m, 3) for m in c["seed_means"].values())
        out.append(f"| {SHORT[r]} | {cell(c['stats'])} | {means} | " + " | ".join([cell(stats(list(averaged(savings(rates[r], judged, keys=(s,))).values()))) for s in STREAMS] + marks) + f" | **{c['verdict']}** |")
    out += ["", f"- 判定する腕：{NAMES[judged]}。「主な記号」には、符号のほかに、記号のためにファイルが使う分（1つずつ書く記号、表の範囲、列の最後の状態）を入れる。streamの列は、符号だけ。", ""]
    if judged == "learning" and all(whole(rates[r], ("still",), scenes) for r in there):
        out += ["復号しながらの学びの分（学ばない同じ頭に対する、シーンごとの節約、%。記述だけ）：", "", "| λ | 主な記号 | fea | feq | geo |", "|---" * 5 + "|"]
        out += [f"| {SHORT[r]} | " + " | ".join(cell(stats(list(averaged(savings(rates[r], "learning", "still", ks)).values()))) for ks in (MAIN, *((s,) for s in STREAMS))) + " |" for r in there] + [""]
    if MIDDLE in there and len(there) > 1:
        out += ["### H94-L：得は、レートで変わるか（λ4e-4との、シーンごとの差。ポイント）", "", "| λ | 主な記号 | fea | feq | geo | 読み |", "|---" * 6 + "|"]
        for r in (r for r in there if r != MIDDLE):
            cells = []
            for ks in (MAIN, *((s,) for s in STREAMS)):
                a, b = averaged(savings(rates[r], judged, keys=ks)), averaged(savings(rates[MIDDLE], judged, keys=ks))
                cells.append(stats([a[sid] - b[sid] for sid in a if sid in b]))
            word = "得はレートで変わる" if abs(cells[0]["mean"]) > 2 * cells[0]["se"] and abs(cells[0]["mean"]) >= DEPENDS else "ほぼ同じ"
            out.append(f"| {SHORT[r]} | " + " | ".join(cell(c) for c in cells) + f" | **{word}** |")
        out.append("")
    return out


def files(rates: dict, own: dict, pictures: dict | None, judged: str) -> list[str]:
    """H94-B. `own`: {rate: {scene: bytes of FCGS's own file}}."""
    out = ["### H94-B：ファイル全体（`len(scene.bin)`、同じ符号器で書いたF0に対して）", ""]
    arms = [a for a in ("FM", "still", "learning") if a == "FM" or a in ways()["arms"]]
    if pictures is None or not all(own[r] and whole(rates[r], ("F0", *arms), set(pictures)) for r in RATES):
        return [*out, "- 3つのλと画質がそろってから。", ""]
    n, bytes_ = len(pictures), {r: {a: {s: {sid: size(rates[r][a][s][sid]) for sid in pictures} for s in SEEDS} for a in ("F0", *arms)} for r in RATES}
    out += ["| λ | PSNR | SSIM | LPIPS | FCGS自身のファイル（MiB/シーン） | F0 | " + " | ".join(NAMES[a] for a in arms) + " | " + " | ".join(f"{NAMES[a]} vs F0（%）" for a in arms) + " | F0 vs FCGS自身（%） |",
            "|---" * (7 + 2 * len(arms)) + "|"]
    for r in RATES:
        q = [sum(p[r][k] for p in pictures.values()) / n for k in ("psnr", "ssim", "lpips")]
        mean = {a: sum(sum(v.values()) for v in bytes_[r][a].values()) / len(SEEDS) / n * 8 / MIB for a in ("F0", *arms)}
        change = [stats([sum(100.0 * (bytes_[r][a][s][sid] / bytes_[r]["F0"][s][sid] - 1) for s in SEEDS) / len(SEEDS) for sid in pictures]) for a in arms]
        cut = stats([100.0 * (bytes_[r]["F0"][0][sid] / own[r][sid] - 1) for sid in pictures])
        out.append(f"| {SHORT[r]} | {q[0]:.3f} | {q[1]:.4f} | {q[2]:.4f} | {sum(own[r][sid] for sid in pictures) / n * 8 / MIB:.2f} | " + " | ".join(f"{mean[a]:.2f}" for a in ("F0", *arms)) + " | "
                   + " | ".join(f"{signed(c['mean'], 2)} ± {c['se']:.2f}" for c in (*change, cut)) + " |")
    out.append("")
    for a in arms:
        sizes, both = {r: bytes_[r][a] for r in RATES}, []
        for reference in ({r: bytes_[r]["F0"] for r in RATES}, {r: {s: own[r] for s in SEEDS} for r in RATES}):
            c = rates_of(sizes, reference, pictures)
            both.append((stats(c["rate"]), stats(c["psnr"]), c["without_curve"]))
        (x, y, odd), (z, _, _) = both
        out.append(f"- {NAMES[a]} vs F0：BD-rate {signed(x['mean'], 2)} ± {x['se']:.2f}%、BD-PSNR {signed(y['mean'], 3)} ± {y['se']:.3f} dB（3点が曲線にならないシーン：{odd}）。"
                   + (f"読み：**{reading(x)}**（目標 −10.11%）。" if a == judged else "") + f"FCGS自身のファイルに対しては{signed(z['mean'], 2)} ± {z['se']:.2f}%（記述。入れ物の得を含む）。")
    return [*out, ""]


def read_back(rates: dict, read: dict) -> list[str]:
    out = ["### 読み戻し（別のプロセスで復号し、SHA-256で比べる）", "", "| λ | 腕 | seed | 読んだファイル | 書いた側の写しと一致 | FCGSの記号と一致 |", "|---" * 6 + "|"]
    for r in RATES:
        for a, per in read[r].items():
            for s, got in per.items():
                if a != "F0" or s == SEEDS[0]:
                    written = rates[r].get(a, {}).get(s, {})
                    assert all(sid in written for sid in got), (r, a, s)
                    out.append(f"| {SHORT[r]} | {NAMES[a]} | {'—' if a == 'F0' else s} | {len(got)}/{len(written)} | {sum(bool(v['all_equal']) for v in got.values())} | {sum(bool(v['fcgs_equal']) for v in got.values())} |")
    return [*out, ""] if len(out) > 4 else [*out[:2], "- まだない。", ""]


def fcgs_files(rate: str) -> dict | None:
    """{scene: bytes} of FCGS's own files: the streams every arm shares, and its coder's main symbols."""
    got = scenes_of(E069 / f"lmb{rate}" / "F0" / "results.json", "test")
    return got and {sid: (sum(r["side"].values()) + sum(r[s]["coded"] for s in STREAMS)) / 8 for sid, r in got.items()}


def block() -> str:
    pictures, judged = scenes_of(E094 / "quality" / "official" / "results.json", "scenes"), ways()["judged"]
    rates, own = {r: load(r) for r in RATES}, {r: fcgs_files(r) for r in RATES}
    head = ["### 集計（`python -m gsclab.analysis.fcgs_rapid_rates` が自動生成。事前に固定した基準をそのまま当てる）", ""]
    scenes = set(own[MIDDLE] or ())
    return "\n".join([*head, *asked(rates, scenes, judged), *files(rates, own, pictures, judged), *read_back(rates, {r: load(r, mode="decode") for r in RATES})]) + "\n"


def main() -> int:
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
