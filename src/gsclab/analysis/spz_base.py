"""E100 (docs/experiments/E100_spz_base.md): the symbols of SPZ, a format without any learnt part, under the heads that read a scene's own decoded rows.

  outputs/E100/other_coders.json              hand_probes/E100/e100_other_coders.py: per scene the format's own bytes (versions 3 and 4) and the general compressors' (every tool and layout)
  outputs/E100/stage1/seed<s>/results.json    gsclab.spz_base mode=scenes: two heads that no scene has taught, learning inside the scene ("fresh"): V reads the decoded rows, F does not
  outputs/E100/stage2/seed<s>/results.json    the same two heads trained on other scenes, as they are ("still"), and V going on learning ("learning")
  outputs/E100/quality/results.json           mode=quality: the pictures of the uncompressed scenes and of what SPZ makes of them

B(way) = the bytes of the attributes (colours and shape) as FCGS's coder counts them; the best general compressor is chosen per scene and stream after the fact. Per scene, the two seeds averaged,
E084's criteria 1-3 and the note's lines:

    H100-M   100 (B(F) - B(V)) / B(F)                             for "fresh" (stage 1) and for "still" (stage 2)
    H100-G   100 (B(general) - B(V fresh)) / B(general)
    H100-S   100 (B(V fresh) - B(V learning)) / B(V fresh)        with criterion 4 (0.5 %) and the line for "the same"

    python -m gsclab.analysis.spz_base
"""
import json
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block
from .fcgs_learning_head import run_of
from .fcgs_posterior_source import SEEDS, SMALL, cell, criteria, stats

NOTE = NOTES / "E100_spz_base.md"
STREAMS = ("feq", "geo")
HEADS = {"VPADKGL.att+AT-FM": "V", "FAKG.att-FM": "F"}
CLEAR = 10.0                                                           # % (H100-M, H100-G)
FORMAT = {"feq": ("colors", "sh"), "geo": ("alphas", "scales", "rotations")}                    # version 4's streams of the attributes
NAMES = {"F fresh": "まっさらな頭、記憶なし", "V fresh": "まっさらな頭、記憶あり", "F still": "学んだ頭、記憶なし", "V still": "学んだ頭、記憶あり", "V learning": "学んだ頭、記憶あり、学び続ける"}


def way(name: str) -> str:
    """"V fresh", "F still", ...: the head and how it is used, from an arm's name (the words after the `@`: gsclab.fcgs_replay)."""
    base, _, learn = name.partition("@")
    return f"{HEADS[base]} {'still' if not learn else 'fresh' if 'fresh=1' in learn.split('+') else 'learning'}"


def runs(root: Path) -> dict:
    """{seed: {scene: {"gaussians", "positions", stream: {way: the coder's bytes, "marginals": the ideal bytes of one mixture a channel}}}} of what is measured."""
    out = {}
    for seed in SEEDS:
        scenes = {}
        for stage in ("stage1", "stage2"):
            for sid, rec in (run_of(root / stage / f"seed{seed}" / "results.json") or {}).items():
                here = scenes.setdefault(sid, {"gaussians": rec["gaussians"], "positions": rec["positions"], **{s: {} for s in STREAMS}})
                assert (here["gaussians"], here["positions"]) == (rec["gaussians"], rec["positions"]), (seed, stage, sid)
                for s in STREAMS:
                    here[s].update({way(a): v / 8 for a, v in rec[s]["coded"].items()})
                    here[s]["marginals"] = rec[s]["ideal"]["FM"] / 8
        if scenes:
            out[seed] = scenes
    return out


def best_of(rec: dict, stream: str) -> tuple[float, str]:
    """The smallest of the general compressors' files of a stream, and which one it is."""
    return min((v, k) for k, v in rec[stream].items() if k != "histograms")


def has(per: dict, *ways: str) -> bool:
    return bool(per) and all(w in rec[s] for scenes in per.values() for rec in scenes.values() for s in STREAMS for w in ways)


def less(per: dict, ref, arm, streams=STREAMS) -> dict:
    """{seed: {scene: 100 (B(ref) - B(arm)) / B(ref)}}; `ref`, `arm`: a way's name, or what gives a scene's bytes of a stream (sid, stream)."""
    def bytes_of(which, sid: str, rec: dict) -> float:
        return sum(rec[s][which] if isinstance(which, str) else which(sid, s) for s in streams)

    return {seed: {sid: 100.0 * (1.0 - bytes_of(arm, sid, rec) / bytes_of(ref, sid, rec)) for sid, rec in scenes.items()} for seed, scenes in per.items()}


def passed(c: dict, *which: str) -> bool:
    return all(c["criteria"][i] for i in which)


def about_memory(c: dict) -> str:
    """H100-M's reading."""
    return "SPZでは効かない" if not passed(c, "1", "2", "3") else "復号済みの行を読む得は、FCGSの記号に限らない" if c["stats"]["mean"] >= CLEAR else "SPZでも効くが、小さい"


def about_general(c: dict) -> str:
    """H100-G's reading."""
    return "汎用の圧縮器に勝てない" if not passed(c, "1", "2", "3") else "学習なしで、どの汎用の圧縮器より、はっきり小さい" if c["stats"]["mean"] >= CLEAR else "差は小さい"


def about_shared(c: dict) -> str:
    """H100-S's reading."""
    st = c["stats"]
    if passed(c, "1", "2", "3", "4"):
        return "学んだ部品のない土台でも、ほかのシーンで学んだ読み方は要る"
    if passed(c, "1", "2", "3"):
        return "小さな効き目"
    if abs(st["mean"]) + 2 * st["se"] < SMALL:
        return "読み方は、シーンの中だけで学べる"
    return "差は見えなかったが、同じとは言えない" + ("（平均は負：シーンの中だけで育てた頭のほうが小さい）" if st["mean"] < 0 else "")


def verdict_lines(per: dict, others: dict) -> list[str]:
    done = "" if len(per) == len(SEEDS) else "（まだseedが1つ。判定は2つ揃ってから）"
    marks = lambda c, which: "・".join("○" if c["criteria"][i] else "×" for i in which)           # noqa: E731
    line = lambda name, c, which, text: (f"- **{name}**：{cell(c['stats'])}%、seedごと {' / '.join(f'{m:+.3f}' for m in c['seed_means'].values())}、1シーンを除いた平均の最小 {c['stats']['loo_min']:+.3f}、"       # noqa: E731
                                         f"基準{which[0]}〜{which[-1]}は{marks(c, which)} → **{text}**{done}。")
    out = []
    for stage, how in (("段1、まっさらな頭どうし", "fresh"), ("段2、学んだ頭どうし", "still")):
        if has(per, f"F {how}", f"V {how}"):
            c = criteria(less(per, f"F {how}", f"V {how}"))
            out.append(line(f"H100-M（{stage}）", c, "123", about_memory(c)))
    if has(per, "V fresh") and all(sid in others for scenes in per.values() for sid in scenes):
        c = criteria(less(per, lambda sid, s: best_of(others[sid], s)[0], "V fresh"))
        out.append(line("H100-G", c, "123", about_general(c)))
    if has(per, "V fresh", "V learning"):
        c = criteria(less(per, "V fresh", "V learning"))
        out.append(line("H100-S", c, "1234", about_shared(c)))
    return out


def table_lines(per: dict, others: dict) -> list[str]:
    """Bytes a Gaussian, the scenes' means (the seeds averaged)."""
    scenes = sorted(set.intersection(*(set(v) for v in per.values())) & set(others)) if per else sorted(others)
    if not scenes:
        return []
    some = next(iter(per.values())) if per else {}
    count = {sid: others[sid]["gaussians"] for sid in scenes}
    mean = lambda of: sum(of(sid) / count[sid] for sid in scenes) / len(scenes)                    # noqa: E731
    rows = [("SPZ 版4（形式そのもの）", *(mean(lambda sid, s=s: sum(others[sid]["spz4"][k] for k in FORMAT[s])) for s in STREAMS), mean(lambda sid: others[sid]["spz4"]["positions"])),
            ("汎用の圧縮器の最良（シーンと種類ごとに選ぶ）", *(mean(lambda sid, s=s: best_of(others[sid], s)[0]) for s in STREAMS), None)]
    if per:
        rows.append(("動かない混合だけ（1チャネルに1つ、理想）", *(mean(lambda sid, s=s: sum(v[sid][s]["marginals"] for v in per.values()) / len(per)) for s in STREAMS), None))
    for w, name in NAMES.items():
        if per and has(per, w):
            rows.append((name, *(mean(lambda sid, s=s, w=w: sum(v[sid][s][w] for v in per.values()) / len(per)) for s in STREAMS), None))
    own = mean(lambda sid: some[sid]["positions"]) if some else None
    out = [f"1個あたりのバイト（{len(scenes)}シーンの平均。位置は、形式そのものはzstd、ほかはG-PCCの実ファイル）：", "", "| 書き方 | 色（feq） | 形（geo） | 属性の合計 | ファイル全体 |", "|---|---|---|---|---|"]
    for name, feq, geo, at in rows:
        at = own if at is None else at
        out.append(f"| {name} | {feq:.3f} | {geo:.3f} | {feq + geo:.3f} | {'—' if at is None else f'{feq + geo + at:.3f}'} |")
    out += [f"| SPZ 版3（形式そのもの、全体に1つのgzip） | | | | {mean(lambda sid: others[sid]['spz3']):.3f} |", ""]
    tools = {}
    for sid in scenes:
        for s in STREAMS:
            tools.setdefault(s, []).append(best_of(others[sid], s)[1])
    return out + ["- 汎用の圧縮器の最良に選ばれたもの：" + "、".join(f"{s}は" + "・".join(f"{k}（{v.count(k)}シーン）" for k in sorted(set(v), key=v.count, reverse=True)) for s, v in tools.items()) + "。", ""]


def described_lines(per: dict, others: dict) -> list[str]:
    """Not used by the verdicts: the comparisons a stream at a time, and the scenes in the order of their size."""
    pairs = [("記憶の得、まっさらな頭", "F fresh", "V fresh"), ("記憶の得、学んだ頭", "F still", "V still"), ("学んだ頭（`still`）が、まっさらな頭より小さい分", "V fresh", "V still"),
             ("学び続ける得（`learning`と`still`）", "V still", "V learning"), ("学んだ読み方の値打ち（`learning`と`fresh`）", "V fresh", "V learning")]
    pairs = [(name, a, b) for name, a, b in pairs if has(per, a, b)]
    both = lambda v: [sum(x[sid] for x in v.values()) / len(v) for sid in sorted(set.intersection(*(set(x) for x in v.values())))]            # noqa: E731
    if not pairs:
        return []
    out = ["| 比べ（%、平均 ± SE） | 属性の合計 | 色（feq） | 形（geo） |", "|---|---|---|---|"]
    out += [f"| {name} | " + " | ".join(cell(stats(both(less(per, a, b, ss)))) for ss in (STREAMS, *((s,) for s in STREAMS))) + " |" for name, a, b in pairs]
    some = next(iter(per.values()))
    shown = [w for w in NAMES if has(per, w)]
    out += ["", "| シーン | M個 | 汎用の最良 | " + " | ".join(NAMES[w] for w in shown) + " |", "|---|---|---|" + "---|" * len(shown)]
    for sid in sorted(some, key=lambda k: some[k]["gaussians"]):
        n = some[sid]["gaussians"]
        general = f"{sum(best_of(others[sid], s)[0] for s in STREAMS) / n:.2f}" if sid in others else "—"
        out.append(f"| {sid[:12]} | {n / 1e6:.2f} | {general} | " + " | ".join(f"{sum(v[sid][s][w] for v in per.values() if sid in v for s in STREAMS) / sum(sid in v for v in per.values()) / n:.2f}" for w in shown) + " |")
    return out + [""]


def picture_lines(root: Path) -> list[str]:
    path, theirs = root / "quality" / "results.json", root.parent / "E094" / "quality" / "official" / "results.json"
    if not path.exists():
        return []
    ours = json.loads(path.read_text())["fcgs"]["scenes"]
    fcgs = json.loads(theirs.read_text())["fcgs"]["scenes"] if theirs.exists() else {}
    keys = ("psnr", "ssim", "lpips")
    mean = lambda recs, rate: " | ".join(f"{sum(r[rate][k] for r in recs) / len(recs):.{3 if k == 'psnr' else 4}f}" for k in keys)           # noqa: E731
    out = [f"画質（{len(ours)}シーンの平均。頭は可逆なので、どの書き方でも同じ）：", "", "| | PSNR | SSIM | LPIPS |", "|---|---|---|---|", f"| 圧縮なし | {mean(list(ours.values()), 'uncompressed')} |",
           f"| SPZ（決まった設定） | {mean(list(ours.values()), 'spz')} |"]
    if set(ours) <= set(fcgs):
        out += [f"| FCGS λ{r}（[E094](E094_fcgs_combined_rates.md)の同じシーン） | {mean([fcgs[sid] for sid in ours], r)} |" for r in ("0.0001", "0.0004", "0.0016")]
    return out + [""]


def block(root: Path = OUTPUTS / "E100") -> str:
    path = root / "other_coders.json"
    per, others = runs(root), json.loads(path.read_text()) if path.exists() else {}
    out = ["### 集計（`python -m gsclab.analysis.spz_base` が自動生成。事前に固定した基準をそのまま当てる）", ""]
    if not per and not others:
        return "\n".join(out + ["- まだない。", ""]) + "\n"
    verdicts = verdict_lines(per, others)
    return "\n".join(out + verdicts + [""] * bool(verdicts) + table_lines(per, others) + described_lines(per, others) + picture_lines(root)) + "\n"


def main() -> int:
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
