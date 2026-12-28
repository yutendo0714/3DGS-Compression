"""E098's block (docs/experiments/E098_fcgs_times.md): the seconds and the card's memory that FCGS, FM and the final head need to write a scene and to read it back. From gsclab.fcgs_times' files.

    python -m gsclab.analysis.fcgs_times
"""
from __future__ import annotations

import json
from pathlib import Path

from ..fcgs_times import WAYS
from ..paths import OUTPUTS
from .baselines import NOTES, replace_block

ROOT, NOTE = OUTPUTS / "E098" / "times", NOTES / "E098_fcgs_times.md"
FAR = 10.0                                                              # reading: from so many times FCGS's decoding on, lighter heads are asked for before the paper
STEADY = 0.8                                                            # a run counts if the card was always at least so fast, before it and after each of its rounds, as at its fastest beside any run
SAY = {"fcgs": "FCGS（公式のコード）", "capped": "FCGS（同じコード、確保するメモリを22 GiBまでに抑えて）", "fm": "FM（FCGSの符号器）", "still": "`still`（学びを足さない頭）", "learning": "`learning`（学び続ける頭）",
       "full": "E092の全部入り", "no_regression": "E092の、回帰（L）なし", "no_attention": "E092の、引いた行への注意なし", "rapid": "`still`と同じ頭、専用のカーネル（E101）", "rapid_learning": "`learning`と同じ頭、専用のカーネル（E101、記述）"}


def load(root: Path = ROOT) -> dict:
    """What there is: the note's four ways, then any other arm of the config."""
    more = sorted(p.parent.name for p in root.glob("*/results.json") if p.parent.name not in WAYS)
    return {w: json.loads((root / w / "results.json").read_text())["times"] for w in (*WAYS, *more) if (root / w / "results.json").exists()}


def beside(root: Path = ROOT.parent) -> dict:
    """What was timed apart from the ways of `load`: "capped", FCGS once more with what PyTorch may reserve kept below the card's memory (the note, 2026-12-28 15:56; None: not yet), and "first", the first
    times of the ways that were timed again because the card was too slow beside them."""
    one = lambda p: json.loads(p.read_text())["times"]                                                                         # noqa: E731
    capped = root / "capped" / "fcgs" / "results.json"
    return {"capped": one(capped) if capped.exists() else None, "first": {p.parent.name: one(p) for p in sorted((root / "first").glob("*/results.json"))}}


def fastest(fcgs: dict, capped: dict | None) -> dict:
    """Of FCGS's two measurements the one that decodes the scenes in less time (fixed before any head was timed)."""
    return min((got for got in (fcgs, capped) if got), key=lambda got: total(got, "decode"))


def total(got: dict, what: str) -> float:
    """Seconds of a way's last round over all scenes."""
    return sum(s["rounds"][-1][what] for s in got["scenes"].values())


def cut(per: dict, scenes) -> dict:
    """The ways with these scenes only."""
    return {w: {**got, "scenes": {k: v for k, v in got["scenes"].items() if k in scenes}} for w, got in per.items()}


def gaussians(got: dict) -> int:
    return sum(s["gaussians"] for s in got["scenes"].values())


def unsteady(per: dict) -> list[str]:
    """The ways beside which the card was slower than STEADY of its fastest: they are to be timed again."""
    best = max(v for got in per.values() for v in got["speed"])
    return [w for w, got in per.items() if min(got["speed"]) < STEADY * best]


def reading(per: dict, capped: dict | None = None, first: dict | None = None) -> list[str]:
    own = fastest(per["fcgs"], capped)
    ratio = total(per["still"], "decode") / total(own, "decode")
    more = total(per["learning"], "decode") / total(per["still"], "decode")
    per = {**per, **({"capped": capped} if capped else {})}
    slow = unsteady(per)
    out = ["- カードの速さ（行列の積、TFLOP/s、測りの前と1回ごとの後。最低〜最高）：" + "、".join(f"{w} {min(got['speed']):.1f}〜{max(got['speed']):.1f}" for w, got in per.items())
           + ("。いつも一番速いときの8割以上。" if not slow else f"。**{'・'.join(slow)}は8割を下回ったので、測り直す。**"),
           f"- 復号の時間（3シーンの合計）：`still`はFCGSの**{ratio:.1f}倍**、`learning`は`still`の{more:.1f}倍 → "
           + ("**軽い頭の実験を、論文の前に登録する。**" if ratio > FAR else "**頭はこのままにして、時間を書く。**")]
    if capped:
        each = [s["rounds"][-1]["decode"] / own["scenes"][k]["rounds"][-1]["decode"] for k, s in per["still"]["scenes"].items()]
        out.insert(1, f"- FCGSの復号（3シーンの合計）：そのまま{total(per['fcgs'], 'decode'):.1f}秒、確保するメモリを22 GiBまでに抑えて{total(capped, 'decode'):.1f}秒。下の比には、速いほうを使う"
                      f"（シーンごとの、`still`の倍率：{'・'.join(f'{r:.1f}' for r in each)}）。")
    for w, got in (first or {}).items():
        out.append(f"- {w}の、測り直す前の値（{gaussians(got) / 1e6:.2f} M個の合計）：符号化{total(got, 'encode'):.1f}秒、復号{total(got, 'decode'):.1f}秒（カードの速さは{min(got['speed']):.1f}〜{max(got['speed']):.1f} TFLOP/s）。"
                   + (f"測り直した値は{total(per[w], 'encode'):.1f}秒と{total(per[w], 'decode'):.1f}秒。" if w in per else ""))
    wrong = {w: sum(not r["exact"] for s in got["scenes"].values() for r in s["rounds"]) for w, got in per.items()}
    out.append("- 復号の一致：" + ("どの回も一致した。" if not any(wrong.values()) else "、".join(f"**{w}で{n}回、書いたものと違う値が戻った**" for w, n in wrong.items() if n) + "。"))
    return [*out, ""]


def table(per: dict) -> list[str]:
    scenes = list(next(iter(per.values()))["scenes"].items())
    out = ["| 方法 | " + " | ".join(f"{s['gaussians'] / 1e6:.2f} M個：符号化／復号（秒）" for _, s in scenes) + " | 100万個あたり：符号化／復号（秒） | カードのメモリの山（GiB）：符号化／復号 |", "|---" * (len(scenes) + 3) + "|"]
    for w, got in per.items():
        cells = [f"{s['rounds'][-1]['encode']:.1f}／{s['rounds'][-1]['decode']:.1f}" for s in got["scenes"].values()]
        n = gaussians(got) / 1e6
        gib = [max(r[k][0] for s in got["scenes"].values() for r in s["rounds"]) for k in ("encode_gib", "decode_gib")]
        out.append(f"| {SAY.get(w, w)} | " + " | ".join(cells) + f" | {total(got, 'encode') / n:.1f}／{total(got, 'decode') / n:.1f} | {gib[0]:.2f}／{gib[1]:.2f} |")
    return [*out, ""]


KINDS = {"FM": "FMの網と、引いた行の特徴", "search": "近い行を探す", "first pass": "頭の1回目（回帰の計算も含む）", "channels": "頭の、チャネルごとの計算", "coder": "確率の表と算術符号", "learning": "復号しながらの学び",
         "positions": "位置（G-PCC）", "rest": "そのほか"}
SIDE = ("xyz", "mask", "fea_hyp", "feq_hyp", "geo_hyp")


def streams(per: dict) -> list[str]:
    """What each stream of the head saves against FM, and what its decoding costs, over all scenes: the bytes that a second buys. (FM's codec here is the plain one, not made for speed: its seconds are
    more than FM needs, so the head's additional ones are less than they are.)"""
    last = {w: [s["rounds"][-1] for s in got["scenes"].values()] for w, got in per.items()}
    size = lambda w, s: sum(r["ledger"][s] + (r["ledger"].get("still", 0) + r["ledger"].get("fea_ranges", 0) if s == "fea" else r["ledger"].get(f"{s}_ranges", 0)) for r in last[w])      # noqa: E731
    n = len(next(iter(per.values()))["scenes"])
    out = [f"| 記号 | 方法 | 復号（秒、{n}シーンの合計） | バイト（{n}シーンの合計、MB） | FMより減ったバイト（MB） | FMに戻して縮む復号1秒あたり、増えるバイト（kB） |", "|---" * 6 + "|"]
    for s in ("fea", "feq", "geo"):
        for w in (w for w in per if w != "fcgs"):
            sec, b = sum(r["steps"]["decode"][s] for r in last[w]), size(w, s)
            less, more = size("fm", s) - b, sec - sum(r["steps"]["decode"][s] for r in last["fm"])
            out.append(f"| {s} | {w} | {sec:.1f} | {b / 1e6:.3f} | " + ("—" if w == "fm" else f"{less / 1e6:.3f}") + " | " + (f"{less / 1e3 / more:.1f}" if w != "fm" and more > 0 else "—") + " |")
    return [*out, ""]


def files(per: dict) -> list[str]:
    """The real files' bytes: what all ways share, the main symbols, and the rest (headers, ranges), over all scenes."""
    out = ["| 方法 | ファイル（3シーンの合計、MB） | 位置・mask・ハイパープライア | 主な記号 | そのほか | FCGSのファイルに対して |", "|---" * 6 + "|"]
    whole = {w: sum(s["rounds"][-1]["bytes"] for s in got["scenes"].values()) for w, got in per.items()}
    for w, got in per.items():
        led = [s["rounds"][-1]["ledger"] for s in got["scenes"].values()]
        side, main = (sum(l.get(k, 0) for l in led for k in keys) for keys in (SIDE, ("fea", "feq", "geo", "still")))
        out.append(f"| {SAY.get(w, w)} | {whole[w] / 1e6:.3f} | {side / 1e6:.3f} | {main / 1e6:.3f} | {(whole[w] - side - main) / 1e6:.4f} | {100 * (whole[w] / whole['fcgs'] - 1):+.2f}% |")
    return [*out, ""]


def split(per: dict, kinds: dict = KINDS) -> list[str]:
    """Where a codec's time goes: the shares of the round in which the card is waited for between the kinds of work."""
    ways = [w for w, got in per.items() if "split" in got]
    if not ways:
        return []
    out = ["作業の種類ごとの内訳（一番小さいシーン。種類の境目ごとにカードを待つ、別の回。待つ分だけ合計は長いので、割合だけを読む）：", "",
           "| 作業 | " + " | ".join(f"{w}：{say}" for w in ways for say in ("符号化", "復号")) + " |", "|---" * (2 * len(ways) + 1) + "|"]
    for k, say in kinds.items():
        cells = []
        for w in ways:
            for side in ("encode", "decode"):
                v = per[w]["split"]["split"][side]
                cells.append(f"{100 * v.get(k, 0.0) / sum(v.values()):.0f}%")
        out.append(f"| {say} | " + " | ".join(cells) + " |")
    return [*out, ""]


def cold(per: dict) -> list[str]:
    """The first round of the first scene beside its last one: what a single scene pays for what later ones reuse."""
    out = []
    for w, got in per.items():
        r = next(iter(got["scenes"].values()))["rounds"]
        out.append(f"{w} {r[0]['encode']:.1f}／{r[0]['decode']:.1f}秒（2回目は{r[-1]['encode']:.1f}／{r[-1]['decode']:.1f}秒。網の読み込みは{got['load_seconds']:.0f}秒、メインメモリの山は{got['main_memory_gib']:.1f} GiB）")
    return ["- 1シーンだけ符号化・復号するとき（一番小さいシーンの1回目）：" + "、".join(out) + "。", ""]


def block(per: dict | None = None, capped: dict | None = None, first: dict | None = None) -> str:
    if per is None:
        per, more = load(), beside()
        lines = block(per, **more)
        return lines if more["capped"] or not set(per) >= set(WAYS) else lines.replace("自動生成。", "自動生成。**確保するメモリを抑えたFCGSの測りがまだないので、倍率の読みは仮である。**", 1)
    head = ["### 集計（`python -m gsclab.analysis.fcgs_times` が自動生成。事前に固定した読み方をそのまま当てる）", ""]
    if not set(per) >= set(WAYS):
        return "\n".join([*head, f"- まだない（{'・'.join(w for w in WAYS if w not in per)}が残っている）。", ""]) + "\n"
    four, more = {w: per[w] for w in WAYS}, {w: got for w, got in per.items() if w not in WAYS}
    rows = {"fcgs": four["fcgs"], **({"capped": capped} if capped else {}), **four}
    lines = [*head, *reading(per, capped, first), *table(rows), *cold(rows), *split(four), *streams(four), *files(four)]
    if more:                                                            # (over the scenes that every one of them has: fewer than the four's)
        few = cut(per, set.intersection(*(set(got["scenes"]) for got in more.values())))
        lines += [f"部品を外した頭（記述。{len(next(iter(few.values()))['scenes'])}シーンだけ。どの方法も、同じシーンでの値）：", "", *table(few), *split({w: few[w] for w in more}), *streams(few)]
    return "\n".join(lines) + "\n"


def main() -> int:
    text = block()
    replace_block(NOTE, text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
