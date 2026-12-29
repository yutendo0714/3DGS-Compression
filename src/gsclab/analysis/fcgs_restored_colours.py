"""E103 (docs/experiments/E103_restored_colours.md): what the pictures gain once a shared network has corrected FCGS's decoded colours, from the records of gsclab.fcgs_restorer (mode=quality).

  outputs/E103/quality/<official | standard>/lmb<rate>/results.json   per scene the scores of `fcgs` (as decoded) and of every network and seed (<kind>_seed<s>), over the same test views
  outputs/E094/rapid/lmb<rate>/<arm>/encode/results.json              the files' bytes: the same with every network, for the files do not change
  outputs/E094/quality/official/results.json                          the pictures as E094 took them: `fcgs` must repeat them

Per scene: d, the gain in PSNR against the photographs (dB), and e, the share (%) of the squared error against the uncompressed scene's pictures that is gone. H103-V reads d (and the curve that its means
make with the files' sizes), H103-M, H103-D and H103-T read e.

    python -m gsclab.analysis.fcgs_restored_colours            # the note's block
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .baselines import replace_block
from .fcgs_combined_rates import E094, RATES, SHORT, scenes_of, signed
from .fcgs_posterior_source import SEEDS, cell, criteria, stats
from .rd import bd_psnr, bd_rate

ROOT = Path(__file__).resolve().parents[3]
E103, NOTE, MIB = ROOT / "outputs" / "E103", ROOT / "docs" / "experiments" / "E103_restored_colours.md", 2 ** 20
KINDS = {"near": "周りの行を読む網（`near`）", "random": "でたらめな行を読む網（`random`）", "dict": "学習した辞書を読む網（`dict`）", "own": "行だけの網（`own`）"}
JUDGED = tuple(r for r in RATES if float(r) > 1e-4)                      # (H103-M, D and T: at the smallest step the colours hardly err)
WORTH, WORSE = -2.0, -0.005                                              # BD-rate (%) from which the gain is worth its network; dB below which a scene has got worse
LEFT_OUT = ("counter", "kitchen", "bonsai")                              # of the 13 standard scenes (E095: not judged)


def load(where: str, rate: str, root: Path = E103) -> dict | None:
    """{scene: its arms' scores}."""
    f = root / "quality" / where / f"lmb{rate}" / "results.json"
    if not f.exists():
        return None
    return {sid: r["arms"] for sid, r in json.loads(f.read_text())["restorer"]["scenes"].items() if where != "standard" or sid not in LEFT_OUT}


def gains(scenes: dict, kind: str, what: str = "psnr") -> dict:
    """{seed: {scene: d (what = "psnr") | e ("error") | the change of SSIM or LPIPS x 1000}}."""
    of = {"psnr": lambda a, b: a["psnr"] - b["psnr"], "error": lambda a, b: 100 * (1 - a["error"] / b["error"]), "ssim": lambda a, b: 1000 * (a["ssim"] - b["ssim"]),
          "lpips": lambda a, b: 1000 * (a["lpips"] - b["lpips"])}[what]
    return {s: {sid: of(arms[f"{kind}_seed{s}"], arms["fcgs"]) for sid, arms in scenes.items()} for s in SEEDS}


def apart(a: dict, b: dict) -> dict:
    return {s: {sid: a[s][sid] - b[s][sid] for sid in a[s]} for s in a}


def over_seeds(per_seed: dict) -> list[float]:
    return [sum(v[sid] for v in per_seed.values()) / len(per_seed) for sid in sorted(next(iter(per_seed.values())))]


def first_three(c: dict) -> bool:
    return all(c["criteria"][k] for k in ("1", "2", "3"))


def curve(records: dict, sizes: dict, kind: str = "near", draws: int = 10000, seed: int = 0) -> dict:
    """The curve of the means over the scenes, with the network's colours against the decoded ones at the same files: BD-rate (%) and BD-PSNR (dB), and the range that 95 % of `draws` sets of scenes drawn
    anew give. sizes {rate: {scene: bytes}}."""
    names = sorted(set.intersection(*(set(records[r]) & set(sizes[r]) for r in RATES)))
    b = np.array([[sizes[r][sid] for r in RATES] for sid in names], float)
    p = np.array([[records[r][sid]["fcgs"]["psnr"] for r in RATES] for sid in names])
    q = np.array([[sum(records[r][sid][f"{kind}_seed{s}"]["psnr"] for s in SEEDS) / len(SEEDS) for r in RATES] for sid in names])
    of = lambda i: (bd_rate(b[i].mean(0), p[i].mean(0), b[i].mean(0), q[i].mean(0)), bd_psnr(b[i].mean(0), p[i].mean(0), b[i].mean(0), q[i].mean(0)))                       # noqa: E731
    rng = np.random.default_rng(seed)
    drawn = np.array([of(rng.integers(len(names), size=len(names))) for _ in range(draws)], float)
    return {"scenes": len(names), "rate": of(slice(None))[0], "psnr": of(slice(None))[1], "rate_range": np.nanpercentile(drawn[:, 0], [2.5, 97.5]).tolist(),
            "psnr_range": np.nanpercentile(drawn[:, 1], [2.5, 97.5]).tolist(), "points": [(b[:, k].mean() / MIB, p[:, k].mean(), q[:, k].mean()) for k in range(len(RATES))]}


def value(records: dict, sizes: dict | None) -> list[str]:
    """H103-V, and what else the pictures' scores say."""
    out = ["### H103-V：直した色の絵（`near` − `fcgs`、公式のtest）", ""]
    there = [r for r in RATES if records.get(r)]
    if not there:
        return [*out, "- まだない。", ""]
    out += ["| λ | d：PSNR（dB、写真に対して） | seedごとの平均 | 1 | 2 | 3 | e：消えた誤差（%） | SSIMの変化（×1000） | LPIPSの変化（×1000） | −0.005 dBより悪いシーン | いちばん悪いシーン（dB） |", "|---" * 11 + "|"]
    held, worse = {}, []
    for r in there:
        c = criteria(gains(records[r], "near"))
        d = over_seeds(gains(records[r], "near"))
        held[r] = first_three(c)
        ssim, lpips = (stats(over_seeds(gains(records[r], "near", k))) for k in ("ssim", "lpips"))
        worse += [f"SSIM（λ{SHORT[r]}）"] * (ssim["mean"] < -2 * ssim["se"]) + [f"LPIPS（λ{SHORT[r]}）"] * (lpips["mean"] > 2 * lpips["se"])
        out.append(f"| {SHORT[r]} | {fine(c['stats'])} | {' / '.join(signed(m, 4) for m in c['seed_means'].values())} | " + " | ".join("○" if c["criteria"][k] else "×" for k in ("1", "2", "3")) +
                   f" | {cell(stats(over_seeds(gains(records[r], 'near', 'error'))))} | {cell(ssim)} | {cell(lpips)} | {sum(v < WORSE for v in d)}/{len(d)} | {signed(min(d), 4)} |")
    out += ["", f"- 見た目の指標：{'平均が2 SEを超えて悪くなったもの：' + '、'.join(worse) if worse else 'SSIMもLPIPSも、平均が2 SEを超えて悪くなるλはない'}。", ""]
    if sizes is None or len(there) < len(RATES):
        return [*out, "- レートに直した量：3つのλの絵と、ファイルの大きさが揃ってから。", ""]
    k = curve(records, sizes)
    span = lambda v, n: " 〜 ".join(signed(x, n) for x in v)                                                                       # noqa: E731
    out += [f"- 平均の曲線（{k['scenes']}シーン、同じファイル）：" + "、".join(f"{b:.3f} MiBで {p:.4f} → {q:.4f} dB" for b, p, q in k["points"]) + "。",
            f"- **BD-rate {signed(k['rate'], 2)}%**（95%の範囲 {span(k['rate_range'], 2)}）、BD-PSNR {signed(k['psnr'], 4)} dB（{span(k['psnr_range'], 4)}）。"]
    if not all(held.values()):
        word = f"どのレートでも直る、とは言えない（1〜3を満たしたλ：{'、'.join(SHORT[r] for r in there if held[r]) or 'なし'}）"
    else:
        word = "値打ちがある" if k["rate"] <= WORTH and k["rate_range"][1] < 0 else "直るが、小さい"
    return [*out, f"- 読み：**{word}**。", ""]


def fine(st: dict) -> str:
    return f"{signed(st['mean'], 4)} ± {st['se']:.4f} ({st['positive']}/{st['n']})"


def memory(records: dict) -> list[str]:
    """H103-M and H103-D."""
    there = [r for r in RATES if records.get(r)]
    out = ["### H103-M・H103-D：何を読むことが効くか（e：消えた誤差、%。公式のtest）", ""]
    if not there:
        return [*out, "- まだない。", ""]
    kinds = [k for k in KINDS if all(f"{k}_seed0" in arms for r in there for arms in records[r].values())]
    e = {r: {k: gains(records[r], k, "error") for k in kinds} for r in there}
    out += ["| λ | " + " | ".join(KINDS[k] for k in kinds) + " |", "|---" * (1 + len(kinds)) + "|"]
    out += [f"| {SHORT[r]} | " + " | ".join(cell(stats(over_seeds(e[r][k]))) for k in kinds) + " |" for r in there]
    pairs = [p for p in (("near", "own"), ("near", "dict"), ("near", "random"), ("dict", "own")) if set(p) <= set(kinds)]
    out += ["", "| λ | " + " | ".join(f"`{a}` − `{b}`（ポイント、1〜3）" for a, b in pairs) + " |", "|---" * (1 + len(pairs)) + "|"]
    c = {(r, p): criteria(apart(e[r][p[0]], e[r][p[1]])) for r in there for p in pairs}
    out += [f"| {SHORT[r]} | " + " | ".join(f"{cell(c[r, p]['stats'])} {'○' if first_three(c[r, p]) else '×'}" for p in pairs) + " |" for r in there]
    out.append("")
    if not all(records.get(r) for r in JUDGED) or not {"near", "own", "dict"} <= set(kinds):
        return out
    ratio = {r: stats(over_seeds(e[r]["own"]))["mean"] / stats(over_seeds(e[r]["near"]))["mean"] for r in JUDGED}
    if not all(first_three(c[r, ("near", "own")]) for r in JUDGED):
        word = "周りを読む得は見えない"
    elif all(v <= 1 / 3 for v in ratio.values()):
        word = "得の大部分は、周りの行を読むことから来る"
    elif all(v >= 2 / 3 for v in ratio.values()):
        word = "行だけを見る後処理で、ほぼ足りる"
    else:
        word = "両方が効く"
    out.append(f"- H103-M：r = e(`own`) / e(`near`) = {'、'.join(f'{ratio[r]:.3f}（λ{SHORT[r]}）' for r in JUDGED)}。読み：**{word}**。")
    beaten, helps = (all(first_three(c[r, p]) for r in JUDGED) for p in (("near", "dict"), ("dict", "own")))
    out.append(f"- H103-D：読み：**{'学習した辞書は、シーンの記憶の代わりにならない' if beaten else '学習した辞書とシーンの記憶の差は、はっきりしない'}**。"
               f"{'辞書にも、値を直す働きがある' if helps else '辞書を足す得は、行だけの網に対して、はっきりしない'}（`dict` − `own`）。")
    return [*out, ""]


def carried(official: dict, standard: dict) -> list[str]:
    """H103-T."""
    out = ["### H103-T：標準のシーンへの持ち越し（判定の10シーン）", ""]
    there = [r for r in RATES if official.get(r) and standard.get(r)]
    if not there:
        return [*out, "- まだない。", ""]
    out += ["| λ | d（dB） | e（%） | 公式の100シーンのe（%） | 比 |", "|---" * 5 + "|"]
    ratio = {}
    for r in there:
        a, b = (stats(over_seeds(gains(v[r], "near", "error"))) for v in (standard, official))
        ratio[r] = a["mean"] / b["mean"]
        out.append(f"| {SHORT[r]} | {fine(stats(over_seeds(gains(standard[r], 'near'))))} | {cell(a)} | {cell(b)} | {ratio[r]:.3f} |")
    out.append("")
    if all(r in ratio for r in JUDGED):
        least = min(ratio[r] for r in JUDGED)
        out += [f"- 読み：**{'持ち越す' if least >= 2 / 3 else '持ち越さない' if least < 1 / 3 else '一部だけ持ち越す'}**（λ4e-4と16e-4の、小さいほうの比 {least:.3f}）。", ""]
    return out


def repeats(records: dict, pictures: dict | None) -> list[str]:
    """The first check: `fcgs` here and in E094. pictures {scene: {rate: scores}}."""
    if not pictures or not any(records.values()):
        return []
    off = max((abs(arms["fcgs"][k] - pictures[sid][r][k]) for r, v in records.items() if v for sid, arms in v.items() if sid in pictures for k in ("psnr", "ssim", "lpips")), default=None)
    return [] if off is None else [f"- 確かめ：直さない絵（`fcgs`）のPSNR・SSIM・LPIPSと、E094の記録との違いは、最大 {off:.1e}。", ""]


def block() -> str:
    from .fcgs_rapid_rates import averaged, size
    from .fcgs_rapid_rates import load as files_of

    official, standard = ({r: load(w, r) for r in RATES} for w in ("official", "standard"))
    sizes = None
    for arm in ("learning", "still", "FM", "F0"):                       # (E094's judged arm where it is there: the first of these that all three rates hold)
        got = {r: files_of(r).get(arm) for r in RATES}
        if all(got.values()) and all(len(v) >= 100 for per in got.values() for v in per.values()):
            sizes = {r: averaged({s: {sid: size(rec) for sid, rec in v.items()} for s, v in got[r].items()}) for r in RATES}
            break
    head = ["### 集計（`python -m gsclab.analysis.fcgs_restored_colours` が自動生成。事前に固定した基準をそのまま当てる）", ""]
    head += [f"- ファイルの大きさは、E094の`{arm}`の実ファイル（seedの平均）。", ""] if sizes is not None else []
    return "\n".join([*head, *repeats(official, scenes_of(E094 / "quality" / "official" / "results.json", "scenes")), *value(official, sizes), *memory(official), *carried(official, standard)]) + "\n"


def main() -> int:
    replace_block(NOTE, block())
    print(f"[note] {NOTE.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
