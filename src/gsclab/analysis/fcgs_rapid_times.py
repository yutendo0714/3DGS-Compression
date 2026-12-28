"""E101's block (docs/experiments/E101_fcgs_rapid.md): the seconds of the rapid codec beside FCGS's and beside those of the same head in the quick codec (E098's measurements), and its bytes beside
the quick codec's. From the files of gsclab.fcgs_rapid_times and gsclab.fcgs_times, and from a file that one process wrote and another one read (`apart`).

    python -m gsclab.analysis.fcgs_rapid_times
"""
from __future__ import annotations

import json
from pathlib import Path

from ..paths import OUTPUTS
from . import fcgs_times as FT
from .baselines import NOTES, replace_block

ROOT, NOTE = OUTPUTS / "E101", NOTES / "E101_fcgs_rapid.md"
MAIN = ("fea", "feq", "geo")
SAME = (-0.3, 0.1)                                                      # H101-B: the main symbols' bytes against the quick codec's, in per cent
KINDS = {"passes": "FM・頭・確率の表・算術符号（1ファイルに1つのグラフ）", "candidates": "引いた行の特徴", "search": "近い行を探す", "surroundings": "位置のまわりの形", "grids": "FCGSの格子の文脈",
         "sides": "mask・ハイパープライア", "colours": "feaの色の復号", "writer": "書く側の記録とまとめ", "positions": "位置（G-PCC）", "rest": "そのほか"}


def load(root: Path = ROOT, way: str = "rapid") -> dict | None:
    """The rapid codec's times; in its ledgers the symbols given one by one bear the name that the quick codec's dead channels have there."""
    path = root / "times" / way / "results.json"
    if not path.exists():
        return None
    got = json.loads(path.read_text())["times"]
    for r in (r for s in got["scenes"].values() for r in s["rounds"]):
        r["ledger"]["still"] = r["ledger"].pop("apart")
    return got


def apart(root: Path = ROOT) -> dict | None:
    """What two processes say of one file: whether every digest of the reader's is the writer's, and FCGS's own."""
    wrote, read = root / "apart" / "scene.bin.json", root / "apart" / "read.pt.json"
    if not (wrote.exists() and read.exists()):
        return None
    w, r = json.loads(wrote.read_text()), json.loads(read.read_text())
    return {"bytes": w["bytes"], "same": w["bytes"] == r["bytes"] and [d["fcgs"] for d in w["digests"]] == r["digests"] == [d["decoder"] for d in w["digests"]]}


def main_bytes(got: dict, s: str) -> int:
    return sum(scene["rounds"][-1]["ledger"][s] for scene in got["scenes"].values())


def learnt(got: dict, old: dict, capped: dict | None) -> str:
    """The form that goes on learning while it decodes: a description, no part of the registered readings."""
    rounds = [r for s in got["scenes"].values() for r in s["rounds"]]
    own, was = FT.total(FT.fastest(old["fcgs"], capped), "decode"), old.get("learning")
    beside = "" if not was else (f"、E098の`learning`（{FT.total(was, 'decode'):.0f}秒）の{FT.total(was, 'decode') / FT.total(got, 'decode'):.0f}分の1。主な記号の合計は、それに対して"
                                 f"{100 * (sum(main_bytes(got, s) for s in MAIN) / sum(main_bytes(was, s) for s in MAIN) - 1):+.2f}%")
    return (f"- 学びながら復号する形（`rapid_learning`、記述）：{len(rounds)}回のうち{sum(r['exact'] for r in rounds)}回で、FCGSが復号するGaussianと1ビットまで一致。復号の合計は{FT.total(got, 'decode'):.1f}秒で、"
            f"FCGSの{FT.total(got, 'decode') / own:.1f}倍{beside}。")


def reading(rapid: dict, old: dict, capped: dict | None, other: dict | None) -> list[str]:
    every = {**old, **({"capped": capped} if capped else {}), "rapid": rapid}
    slow, wrong = "rapid" in FT.unsteady(every), sum(not r["exact"] for s in rapid["scenes"].values() for r in s["rounds"])
    out = [f"- カードの速さ（行列の積、TFLOP/s、測りの前と1回ごとの後）：{min(rapid['speed']):.1f}〜{max(rapid['speed']):.1f}" + ("。**8割を下回ったので、測り直す。**" if slow else "。いつも、E098も合わせて一番速いときの8割以上。")]
    n = sum(len(s["rounds"]) for s in rapid["scenes"].values())
    right = not wrong and bool(other and other["same"])
    out.append(f"- H101-X（正しいか）：{n}回のうち{n - wrong}回で、FCGSが復号するGaussianと1ビットまで一致。1つのプロセスで書き、別のプロセスで読んだファイル：" + ("まだない" if not other else "一致" if other["same"] else "**違った**")
               + ("。→ **正しい。**" if right else "。→ **まだ言えない。**"))
    new, was = (sum(main_bytes(got, s) for s in MAIN) for got in (rapid, old["still"]))
    diff = 100 * (new / was - 1)
    each = "、".join(f"{s} {100 * (main_bytes(rapid, s) / main_bytes(old['still'], s) - 1):+.2f}%" for s in MAIN)
    same = SAME[0] <= diff <= SAME[1]
    out.append(f"- H101-B（大きさは同じか）：主な記号の合計は、E098の`still`に対して**{diff:+.2f}%**（{each}）→ " + ("**同じ（線の内側）。**" if same else "**線の外。原因を書くまで、時間は数えない。**"))
    own = FT.fastest(old["fcgs"], capped)
    ratio = FT.total(rapid, "decode") / FT.total(own, "decode")
    parts = [s["rounds"][-1]["decode"] / own["scenes"][k]["rounds"][-1]["decode"] for k, s in rapid["scenes"].items()]
    say = "同じカードで、FCGSの公開のコードより遅くならない。頭はこのままにする。" if ratio <= 1 else f"FCGSの{ratio:.1f}倍。頭はこのままにする。" if ratio <= FT.FAR else "軽い頭の実験を登録する。"
    counts = right and same and not slow and capped is not None
    out.append(f"- H101-T（時間）：復号の合計は{FT.total(rapid, 'decode'):.1f}秒で、FCGS（速いほうの測り、{FT.total(own, 'decode'):.1f}秒）の**{ratio:.2f}倍**（シーンごとに{'・'.join(f'{r:.2f}' for r in parts)}）、"
               f"E098の`still`の{FT.total(old['still'], 'decode') / FT.total(rapid, 'decode'):.0f}分の1 → " + (f"**{say}**" if counts else "**まだ数えない。**"))
    return [*out, ""]


def block(rapid: dict | None = None, old: dict | None = None, capped: dict | None = None, other: dict | None = None, learning: dict | None = None) -> str:
    head = ["### 集計（`python -m gsclab.analysis.fcgs_rapid_times` が自動生成。事前に固定した読み方をそのまま当てる）", ""]
    if rapid is None:
        rapid, old, capped, other, learning = load(), FT.load(), FT.beside()["capped"], apart(), load(way="rapid_learning")
    if rapid is None or not {"fcgs", "still"} <= set(old):
        return "\n".join([*head, "- まだない。", ""]) + "\n"
    new = {"rapid": rapid, **({"rapid_learning": learning} if learning else {})}
    rows = {"fcgs": old["fcgs"], **({"capped": capped} if capped else {}), "still": old["still"], **new}
    lines = [*head, *reading(rapid, old, capped, other), *([learnt(learning, old, capped), ""] if learning else []), *FT.table(rows), *FT.cold(new), *FT.split(new, KINDS),
             *FT.files({k: v for k, v in rows.items() if k != "capped"})]
    return "\n".join(lines) + "\n"


def main() -> int:
    text = block()
    replace_block(NOTE, text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
