"""E069's dictionary blocks as the descriptive probe reads them (gsclab.probes.fcgs_dict_usage, outputs/E069/dict_usage),
as a table in E069's note between its own markers (<!-- usage:start --> / <!-- usage:end -->, after the results block;
E069's rules and results block are not touched). Descriptive only: dev rows, not part of H69-D / H69-E.

    python -m gsclab.analysis.fcgs_dict_usage
"""
import argparse
import json
import re
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES

NOTE = NOTES / "E069_fcgs_dictionary.md"
REPORTS = OUTPUTS / "E069" / "dict_usage"
STREAMS = ("fea", "feq", "geo")
START, END = "<!-- usage:start -->", "<!-- usage:end -->"


def reports(folder: Path = REPORTS) -> list[dict]:
    out = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
    return sorted(out, key=lambda r: (r["lam"], r["arm"], r["seed"]))


def num(v, digits: int = 2, sign: bool = False) -> str:
    if v is None or v != v:
        return "—"
    return (f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}").replace("-", "−")


def table(rs: list[dict]) -> list[str]:
    lines = ["| λ | 系 | seed | stream | 4つ目の成分の取り分 | 問い合わせ1つが読む項目 | 平均の分布の項目 | 1%以上で最上位の項目 "
             "| 上位8項目の取り分 | 上位8を消す | 乱数の8を消す | 表を乱数に替える |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rs:
        for s in STREAMS:
            v = r["streams"][s]
            lines.append(f"| {r['lam']:g} | {r['arm']} | {r['seed']} | {s} | {num(v['extra_share_pct'], 2)}% "
                         f"| {num(v['per_query_entries'], 1)} | {num(v['mean_dist_entries'], 1)} | {v['entries_top_1pct']} "
                         f"| {num(100 * v['top8_share'], 1)}% | {num(v['knock_top_pct'], 3, sign=True)}% "
                         f"| {num(v['knock_random_pct'], 3, sign=True)}% | {num(v.get('table_swap_pct'), 3, sign=True)}"
                         f"{'%' if 'table_swap_pct' in v else ''} |")
    return lines


def block(rs: list[dict]) -> str:
    lines = ["### 記述：辞書の使われ方（`python -m gsclab.analysis.fcgs_dict_usage` が自動生成。判定に使わない）", "",
             "devの最初の5シーンの最初の部分の、行の5%（λごとに同じ行）。成分の取り分は、4つ目の成分を外したときのビットの増え方。"
             "項目の数は、128のうちの実質の数（exp(entropy)）。消す・替えるは、その行のビットの変わり方（+は増える）。", ""]
    if not rs:
        return "\n".join(lines + ["probeの報告がまだない。", ""]) + "\n"
    return "\n".join(lines + table(rs) + [""]) + "\n"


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
    replace(NOTE, block(reports()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
