"""E103 (docs/experiments/E103_restored_values.md): what the pictures gain once FCGS's decoded numbers are corrected by a network that all scenes share and a last layer that each scene sends, from the records
of gsclab.fcgs_restorer (mode=quality).

  outputs/E103/quality/<official | standard>/lmb<rate>/results.json   per scene the scores of `fcgs` (as decoded), of `near_seed<s>` (with the scene's layer) and `near_seed<s>_bare` (nothing sent), over the
                                                                     same test views, and the layers' bytes
  outputs/E103/quality/controls/lmb<rate>/results.json                every fourth official scene: `means`, `own_seed<s>`, `dict_seed<s>`, each with a layer of the same kind
  outputs/E103/quality/read/lmb<rate>/results.json                    every tenth one with the layers of seed 0 as another process reads them from their files
  outputs/E094/rapid/lmb<rate>/<arm>/encode/results.json              the scenes' files
  outputs/E094/quality/official/results.json                          the pictures as E094 took them: `fcgs` must repeat them

Per scene: d, the gain in PSNR against the photographs (dB); e, the share (%) of the squared error against the uncompressed scene's pictures that is gone (the geometric mean over the views of what is
left: gsclab.fcgs_restorer.left); b, the layer's bytes. H103-V reads d and the curve that the means make with the files' sizes, the layers' bytes counted (where the two curves' qualities do not overlap, the
size at FCGS's best quality); H103-K, H103-M, H103-D and H103-A read g, what is saved of the file at one and the same error with the layers' bytes counted (`saved`), H103-T reads e.

    python -m gsclab.analysis.fcgs_restored_colours            # the note's block
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .baselines import replace_block
from .fcgs_combined_rates import E094, RATES, SHORT, scenes_of, signed
from .fcgs_posterior_source import SEEDS, cell, criteria, stats
from .rd import bd_psnr, bd_rate, rate_at_best

ROOT = Path(__file__).resolve().parents[3]
E103, NOTE, MIB = ROOT / "outputs" / "E103", ROOT / "docs" / "experiments" / "E103_restored_values.md", 2 ** 20
OURS = "near"                                                            # (the network under test; the others are its controls)
CONTROLS = {"means": ("H103-K", "学習した読み方", "手で決めた平均"), "own": ("H103-M", "周りの行を読むこと", "行だけの網"), "dict": ("H103-D", "シーンの記憶（学習した辞書では足りない）", "学習した辞書を読む網"),
            "pooled": ("H103-A", "周りの行を注意で選んで読むこと", "周りの行の平均を読む網")}
JUDGED = tuple(r for r in RATES if float(r) > 1e-4)                      # (the controls and H103-T: at the smallest step the numbers hardly err)
WORTH, WORSE, CLEAR = -5.0, -0.005, {"g": 1.0, "e": 3.0}                 # BD-rate (%) from which the gain is worth it; dB below which a scene has got worse; what is needed gives so much: % of the file (points of e)
LENGTH = 4                                                               # bytes that say how long the layer is
POWER = 0.26                                                             # what a share of the error is worth in the bytes of the files that are compared (gsclab.fcgs_sent_layer.POWER)
LEFT_OUT = ("counter", "kitchen", "bonsai")                              # of the 13 standard scenes (E095: not judged)


def load(where: str, rate: str, root: Path = E103) -> dict | None:
    """{scene: its record}."""
    f = root / "quality" / where / f"lmb{rate}" / "results.json"
    if not f.exists():
        return None
    return {sid: r for sid, r in json.loads(f.read_text())["restorer"]["scenes"].items() if where != "standard" or sid not in LEFT_OUT}


def left(errors: list, before: list) -> float:
    """What is left of the pictures' errors, view by view, as a geometric mean (as gsclab.fcgs_restorer.left)."""
    a, b = np.array(errors) + 1e-9, np.array(before) + 1e-9
    assert len(a) == len(b)
    return float(np.exp(np.log(a / b).mean()))


def arm(kind: str, seed: int) -> str:
    return "means" if kind == "means" else f"{kind[:-5]}_seed{seed}_bare" if kind.endswith("_bare") else f"{kind}_seed{seed}"


def gains(scenes: dict, kind: str, what: str = "psnr") -> dict:
    """{seed: {scene: d (what = "psnr") | e ("error") | the change of SSIM or LPIPS x 1000 | the layer's kB ("bytes")}}."""
    of = {"psnr": lambda a, b: a["psnr"] - b["psnr"], "error": lambda a, b: 100 * (1 - left(a["errors"], b["errors"])), "ssim": lambda a, b: 1000 * (a["ssim"] - b["ssim"]),
          "lpips": lambda a, b: 1000 * (a["lpips"] - b["lpips"])}
    if what == "bytes":
        return {s: {sid: r["bytes"][arm(kind, s)] / 1000 for sid, r in scenes.items()} for s in SEEDS}
    return {s: {sid: of[what](r["arms"][arm(kind, s)], r["arms"]["fcgs"]) for sid, r in scenes.items()} for s in SEEDS}


def apart(a: dict, b: dict) -> dict:
    """a - b by seed, over b's scenes."""
    return {s: {sid: a[s][sid] - b[s][sid] for sid in b[s]} for s in b}


def over_seeds(per_seed: dict) -> list[float]:
    return [sum(v[sid] for v in per_seed.values()) / len(per_seed) for sid in sorted(next(iter(per_seed.values())))]


def first_three(c: dict) -> bool:
    return all(c["criteria"][k] for k in ("1", "2", "3"))


def curve(records: dict, sizes: dict, kind: str = OURS, draws: int = 10000, seed: int = 0) -> dict:
    """The curve of the means over the scenes, corrected (the layers' bytes added to the files) against as decoded: BD-rate (%) and BD-PSNR (dB), and the range that 95 % of `draws` sets of scenes drawn
    anew give. sizes {rate: {scene: bytes}}."""
    names = sorted(set.intersection(*(set(records[r]) & set(sizes[r]) for r in RATES)))
    b = np.array([[sizes[r][sid] for r in RATES] for sid in names], float)
    more = b if kind.endswith("_bare") else b + np.array([[1000 * v[sid] + LENGTH for v in sent] for sid in names for sent in [[dict(zip(sorted(records[r]), over_seeds(gains(records[r], kind, "bytes")))) for r in RATES]]])
    p = np.array([[records[r][sid]["arms"]["fcgs"]["psnr"] for r in RATES] for sid in names])
    q = np.array([[sum(records[r][sid]["arms"][arm(kind, s)]["psnr"] for s in SEEDS) / len(SEEDS) for r in RATES] for sid in names])
    of = lambda i: [f(b[i].mean(0), p[i].mean(0), more[i].mean(0), q[i].mean(0)) for f in (bd_rate, bd_psnr, rate_at_best)]                                              # noqa: E731
    rng = np.random.default_rng(seed)
    drawn, whole = np.array([of(rng.integers(len(names), size=len(names))) for _ in range(draws)], float), of(slice(None))
    span = lambda v: np.nanpercentile(v, [2.5, 97.5]).tolist() if np.isfinite(v).any() else [np.nan, np.nan]                                                             # noqa: E731
    # (the BD-rate is what is judged where nearly all drawn sets of scenes have one)
    return {"scenes": len(names), "rate": whole[0], "psnr": whole[1], "best": whole[2], "rate_range": span(drawn[:, 0]), "psnr_range": span(drawn[:, 1]), "best_range": span(drawn[:, 2]),
            "judged": "rate" if whole[0] is not None and np.isfinite(drawn[:, 0]).mean() >= 0.975 else "best",
            "points": [(b[:, k].mean() / MIB, p[:, k].mean(), more[:, k].mean() / MIB, q[:, k].mean()) for k in range(len(RATES))]}


def value(records: dict, sizes: dict | None) -> list[str]:
    """H103-V, and what else the pictures' scores say."""
    out = [f"### H103-V：直した絵（`{OURS}`、層あり − `fcgs`、公式のtest）", ""]
    there = [r for r in RATES if records.get(r)]
    if not there:
        return [*out, "- まだない。", ""]
    out += ["| λ | d：PSNR（dB、写真に対して） | seedごとの平均 | 1 | 2 | 3 | e：消えた誤差（%） | 層（kB） | 層なしのd（dB） | 層なしのe（%） | SSIMの変化（×1000） | LPIPSの変化（×1000） | −0.005 dBより悪いシーン | いちばん悪いシーン（dB） |", "|---" * 14 + "|"]
    held, worse = {}, []
    for r in there:
        c = criteria(gains(records[r], OURS))
        d = over_seeds(gains(records[r], OURS))
        held[r] = first_three(c)
        ssim, lpips = (stats(over_seeds(gains(records[r], OURS, k))) for k in ("ssim", "lpips"))
        worse += [f"SSIM（λ{SHORT[r]}）"] * (ssim["mean"] < -2 * ssim["se"]) + [f"LPIPS（λ{SHORT[r]}）"] * (lpips["mean"] > 2 * lpips["se"])
        out.append(f"| {SHORT[r]} | {fine(c['stats'])} | {' / '.join(signed(m, 4) for m in c['seed_means'].values())} | " + " | ".join("○" if c["criteria"][k] else "×" for k in ("1", "2", "3")) +
                   f" | {cell(stats(over_seeds(gains(records[r], OURS, 'error'))))} | {stats(over_seeds(gains(records[r], OURS, 'bytes')))['mean']:.2f} | {fine(stats(over_seeds(gains(records[r], OURS + '_bare'))))} | "
                   f"{cell(stats(over_seeds(gains(records[r], OURS + '_bare', 'error'))))} | {cell(ssim)} | {cell(lpips)} | {sum(v < WORSE for v in d)}/{len(d)} | {signed(min(d), 4)} |")
    out += ["", f"- 見た目の指標：{'平均が2 SEを超えて悪くなったもの：' + '、'.join(worse) if worse else 'SSIMもLPIPSも、平均が2 SEを超えて悪くなるλはない'}。", ""]
    if sizes is None or len(there) < len(RATES):
        return [*out, "- レートに直した量：3つのλの絵と、ファイルの大きさが揃ってから。", ""]
    k, bare = curve(records, sizes), curve(records, sizes, OURS + "_bare")
    span = lambda v, n: " 〜 ".join(signed(x, n) for x in v)                                                                       # noqa: E731
    out += [f"- 平均の曲線（{k['scenes']}シーン、層のバイトも入れる）：" + "、".join(f"{b:.3f} MiB・{p:.4f} dB → {m:.3f} MiB・{q:.4f} dB" for b, p, m, q in k["points"]) + "。",
            f"- **{said(k, 'rate')}**（95%の範囲 {span(k['rate_range'], 2)}）、{said(k, 'psnr')}（{span(k['psnr_range'], 4)}）。",
            f"- FCGSのいちばん良い画質（λ1e-4）での大きさの差：**{said(k, 'best')}**（{span(k['best_range'], 2)}）。" + ("PSNRの範囲がほとんど重ならず、BD-rateが定まらないので、こちらで読む。" if k["judged"] == "best" else ""),
            f"- 何も送らないとき（層なし）：{said(bare, 'rate')}（{span(bare['rate_range'], 2)}）、{said(bare, 'psnr')}（記述）。"]
    if not all(held.values()):
        word = f"どのレートでも直る、とは言えない（1〜3を満たしたλ：{'、'.join(SHORT[r] for r in there if held[r]) or 'なし'}）"
    else:
        rate, most = k[k["judged"]], k[k["judged"] + "_range"][1]
        word = "値打ちがある" if rate is not None and rate <= WORTH and most < 0 else "直るが、小さい"
    return [*out, f"- 読み：**{word}**。", ""]


def said(k: dict, what: str) -> str:
    """One of `curve`'s numbers in words; None: the curves do not meet."""
    name, digits, unit = {"rate": ("BD-rate ", 2, "%"), "psnr": ("BD-PSNR ", 4, " dB"), "best": ("", 2, "%")}[what]
    return name + ("定まらない" if k[what] is None else signed(k[what], digits) + unit)


def fine(st: dict) -> str:
    return f"{signed(st['mean'], 4)} ± {st['se']:.4f} ({st['positive']}/{st['n']})"


def saved(scenes: dict, kind: str, sizes: dict) -> dict:
    """{seed: {scene: g}}: what is saved (%) of a scene's file at one and the same error, the layer's bytes counted: FCGS's own rate, too, buys less error for more bytes (gsclab.fcgs_sent_layer.POWER)."""
    e, b = (gains(scenes, kind, what) for what in ("error", "bytes"))
    return {s: {sid: 100 * (1 - (1 + (1000 * b[s][sid] + LENGTH) / sizes[sid]) * (1 - v / 100) ** POWER) for sid, v in e[s].items()} for s in e}


def needed(official: dict, controls: dict, sizes: dict | None = None) -> list[str]:
    """H103-K, H103-M, H103-D and H103-A: the controls that were measured. sizes: {rate: {scene: bytes}}: the arms' layers differ in size, so what they save is read with their bytes counted."""
    there = [r for r in JUDGED if official.get(r) and controls.get(r)]
    out = ["### H103-K・H103-M・H103-D・H103-A：何が要るか（e：消えた誤差、%。どの腕も、同じ形の層を送る）", ""]
    if not there:
        return [*out, "- まだない。", ""]
    out += [f"| λ | 対照 | 対照のe（%） | 同じシーンの`{OURS}`のe（%） | `{OURS}` − 対照（ポイント） | 1〜3 | 層（kB）：対照 / `{OURS}` | バイトも数えた差（ファイルの%） | 1〜3 |", "|---" * 9 + "|"]
    c, had = {}, [k for k in CONTROLS if all(arm(k, s) in next(iter(controls[r].values()))["arms"] for r in there for s in SEEDS)]
    for r in there:
        same = {sid: official[r][sid] for sid in controls[r]}
        near = {what: gains(same, OURS, what) for what in ("error", "bytes")}
        for k in had:
            e, b = (gains(controls[r], k, what) for what in ("error", "bytes"))
            c[r, k, "e"] = apart(near["error"], e)
            at = "— | —"
            if sizes is not None:
                c[r, k, "g"] = apart(saved(same, OURS, sizes[r]), saved(controls[r], k, sizes[r]))
                g = criteria(c[r, k, "g"])
                at = f"{cell(g['stats'])} | {'○' if first_three(g) else '×'}"
            v = criteria(c[r, k, "e"])
            out.append(f"| {SHORT[r]} | `{k}`（{CONTROLS[k][2]}） | {cell(stats(over_seeds(e)))} | {cell(stats(over_seeds(near['error'])))} | {cell(v['stats'])} | {'○' if first_three(v) else '×'} | "
                       f"{stats(over_seeds(b))['mean']:.2f} / {stats(over_seeds(near['bytes']))['mean']:.2f} | {at} |")
    out.append("")
    if len(there) < len(JUDGED) or sizes is None:
        return [*out, "- 読み：2つのλの絵と、ファイルの大きさが揃ってから。", ""]
    for k, (name, what, other) in ((k, CONTROLS[k]) for k in had):
        def read(measure: str) -> tuple:
            d = {r: c[r, k, measure] for r in JUDGED}                                                    # noqa: B023
            ahead, behind = ({r: criteria({s: {sid: way * x for sid, x in v.items()} for s, v in d[r].items()}) for r in JUDGED} for way in (1, -1))
            if all(first_three(v) for v in ahead.values()):
                word = f"{what}が要る" if min(v["stats"]["mean"] for v in ahead.values()) >= CLEAR[measure] else f"{what}は、少し足すだけである"        # noqa: B023
            else:
                word = f"対照（{other}）のほうが良い" if all(first_three(v) for v in behind.values()) else "差は、はっきりしない"                # noqa: B023
            return word, "、".join(f"{signed(ahead[r]['stats']['mean'], 2)}（λ{SHORT[r]}）" for r in JUDGED)
        (word, numbers), (by_e, points) = read("g"), read("e")
        out.append(f"- {name}：`{OURS}` − `{k}` = ファイルの{numbers}%（層のバイトも数える）。読み：**{word}**。（バイトを数えず、eだけなら{points}ポイントで、「{by_e}」。）")
    return [*out, ""]


def carried(official: dict, standard: dict) -> list[str]:
    """H103-T."""
    out = ["### H103-T：標準のシーンへの持ち越し（判定の10シーン）", ""]
    there = [r for r in RATES if official.get(r) and standard.get(r)]
    if not there:
        return [*out, "- まだない。", ""]
    out += ["| λ | d（dB） | e（%） | 層（kB） | 公式の100シーンのe（%） | 比 |", "|---" * 6 + "|"]
    ratio = {}
    for r in there:
        a, b = (stats(over_seeds(gains(v[r], OURS, "error"))) for v in (standard, official))
        ratio[r] = a["mean"] / b["mean"]
        out.append(f"| {SHORT[r]} | {fine(stats(over_seeds(gains(standard[r], OURS))))} | {cell(a)} | {stats(over_seeds(gains(standard[r], OURS, 'bytes')))['mean']:.2f} | {cell(b)} | {ratio[r]:.3f} |")
    out.append("")
    if all(r in ratio for r in JUDGED):
        least = min(ratio[r] for r in JUDGED)
        out += [f"- 読み：**{'持ち越す' if least >= 2 / 3 else '持ち越さない' if least < 1 / 3 else '一部だけ持ち越す'}**（λ4e-4と16e-4の、小さいほうの比 {least:.3f}）。", ""]
    return out


def checks(official: dict, pictures: dict | None, again: dict) -> list[str]:
    """`fcgs` here and in E094 (pictures {scene: {rate: scores}}); the layers read from their files by another process."""
    out = []
    if pictures and any(official.values()):
        off = max((abs(r["arms"]["fcgs"][k] - pictures[sid][lam][k]) for lam, v in official.items() if v for sid, r in v.items() if sid in pictures for k in ("psnr", "ssim", "lpips")), default=None)
        out += [] if off is None else [f"- 確かめ：直さない絵（`fcgs`）のPSNR・SSIM・LPIPSと、E094の記録との違いは、最大 {off:.1e}。"]
    one = arm(OURS, 0)
    pairs = [(r["arms"][one], official[lam][sid]["arms"][one], r["bytes"][one] == official[lam][sid]["bytes"][one]) for lam, v in again.items() if v and official.get(lam)
             for sid, r in v.items() if sid in official[lam]]
    if pairs:
        out.append(f"- 確かめ：別のプロセスが層のファイルから直した絵（{len(pairs)}本）：誤差の違いは最大 {max(100 * abs(a['error'] / b['error'] - 1) for a, b, _ in pairs):.3f}%、"
                   f"PSNRの違いは最大 {max(abs(a['psnr'] - b['psnr']) for a, b, _ in pairs):.1e} dB、バイトは{'すべて同じ' if all(s for *_, s in pairs) else '違うものがある'}。")
    return [*out, ""] if out else []


def block() -> str:
    from .fcgs_rapid_rates import averaged, size
    from .fcgs_rapid_rates import load as files_of

    official, standard, controls, again = ({r: load(w, r) for r in RATES} for w in ("official", "standard", "controls", "read"))
    sizes = None
    for arm_ in ("learning", "still", "FM", "F0"):                      # (E094's judged arm where it is there: the first of these that all three rates hold)
        got = {r: files_of(r).get(arm_) for r in RATES}
        if all(got.values()) and all(len(v) >= 100 for per in got.values() for v in per.values()):
            sizes = {r: averaged({s: {sid: size(rec) for sid, rec in v.items()} for s, v in got[r].items()}) for r in RATES}
            break
    head = ["### 集計（`python -m gsclab.analysis.fcgs_restored_colours` が自動生成。事前に固定した基準をそのまま当てる）", ""]
    head += [f"- ファイルの大きさは、E094の`{arm_}`の実ファイル（seedの平均）に、層のバイトと、その長さの{LENGTH}バイトを足したもの。", ""] if sizes is not None else []
    return "\n".join([*head, *checks(official, scenes_of(E094 / "quality" / "official" / "results.json", "scenes"), again), *value(official, sizes), *needed(official, controls, sizes), *carried(official, standard)]) + "\n"


def main() -> int:
    replace_block(NOTE, block())
    print(f"[note] {NOTE.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
