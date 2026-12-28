"""E096 (docs/experiments/E096_fcgs_thinned_scenes.md): E093's head on thinned scenes (gsclab.thinned_scenes: every fifth scene of FCGS's test list, half or a quarter of its Gaussians), at 4e-4.

Read on real files, as E094's questions are (the addendum of 2026-12-28 on real files):

  outputs/E096/files/<rule>/lmb0.0004/<F0 | FM_seed<s> | still_seed<s> | learning_seed<s>>/{encode,decode}/results.json     gsclab.fcgs_rate_files, codec=rapid
  outputs/E096/quality/<rule>/results.json               gsclab.fcgs_rate_quality: the pictures
  outputs/E094/rapid/lmb0.0004/...                       the same arms' files of the whole scenes; outputs/E094/quality/official: the pictures there

    python -m gsclab.analysis.fcgs_thinned_rates            # the note's block"""
import math
from pathlib import Path

from ..paths import OUTPUTS
from . import fcgs_rapid_rates as RR
from .baselines import NOTES, replace_block
from .fcgs_combined_rates import MIB, MIDDLE, WAYS, scenes_of, signed
from .fcgs_posterior_source import SEEDS, STREAMS, cell, criteria, stats
from .fcgs_standard_rates import CARRIES, PARTLY, arms, judged, marks, mean_of, seeds

NOTE = NOTES / "E096_fcgs_thinned_scenes.md"
E094, E096 = OUTPUTS / "E094", OUTPUTS / "E096"
SET, SCENES, JUDGED, CONTROL = "official/5", 20, ("top0.5", "top0.25"), "random0.5"
RULES = (*JUDGED, CONTROL)
SAY = {"top0.5": "重みの大きい1/2", "top0.25": "重みの大きい1/4", "random0.5": "無作為の1/2（対照）"}


def kept(thin: dict, full: dict) -> dict:
    """Of the same scenes' savings, the thinned ones' mean over the whole ones', and its standard error (one scene left out at a time)."""
    ids = sorted(thin)
    assert ids == sorted(full) and len(ids) > 2, "the same scenes"
    a, b, n = sum(thin.values()), sum(full.values()), len(ids)
    left = [(a - thin[s]) / (b - full[s]) for s in ids]
    mid = sum(left) / n
    return {"k": a / b, "se": math.sqrt((n - 1) / n * sum((v - mid) ** 2 for v in left))}


def reading(ks: list[float]) -> str:
    least = min(ks)
    return "疎なシーンでも残る" if least >= CARRIES else "一部だけ残る" if least >= PARTLY else "残らない"


def load(root: Path = E096, whole: Path = E094) -> dict:
    """{"thin", "read": {rule: {arm: {seed: {scene: record}}}}, "full": the same of the whole scenes, "pictures": {rule: ...}, "full_pictures"}."""
    got = {"thin": {r: RR.load(MIDDLE, root / "files" / r) for r in RULES}, "read": {r: RR.load(MIDDLE, root / "files" / r, "decode") for r in RULES}, "full": RR.load(MIDDLE, whole / "rapid"),
           "pictures": {r: scenes_of(root / "quality" / r / "results.json", "scenes") for r in RULES}, "full_pictures": scenes_of(whole / "quality" / "official" / "results.json", "scenes")}
    ids = next((set(run) for arms_ in got["thin"].values() for per in arms_.values() for run in per.values() if len(run) == SCENES), set())
    got["full"] = {a: {s: {sid: r for sid, r in run.items() if sid in ids} for s, run in per.items()} for a, per in got["full"].items()}
    got["full_pictures"] = got["full_pictures"] and {sid: v for sid, v in got["full_pictures"].items() if sid in ids}
    return got


def lines(got: dict, names: dict, which: str) -> list[str]:
    """`which`: the judged arm ("still" or "learning")."""
    ids = next((set(run) for r in RULES for run in got["thin"][r].get("FM", {}).values()), set())
    there = [r for r in RULES if ids and RR.whole(got["thin"][r], ("FM", which), ids)]
    out = [f"判定する腕：{RR.NAMES[which]}、`{names[which]}`。残した割合1の値は、E094の同じ20シーン。", "", "### H96-T：頭 vs FM（同じ符号器で書いた実ファイルの、主な記号のバイト、20シーン）", ""]
    if there:
        out += ["| 残したもの | 節約（%） | seedごとの平均 | fea | feq | geo | FMのビット/個 | 1 | 2 | 3 | 4 | 読み |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in there:
            c = criteria(RR.savings(got["thin"][r], which))
            parts = " | ".join(cell(stats(list(mean_of(RR.savings(got["thin"][r], which, keys=(s,))).values()))) for s in STREAMS)
            one = got["thin"][r]["FM"][SEEDS[0]].values()
            each = sum(8 * RR.size(v, RR.MAIN) / v["gaussians"] for v in one) / len(one)
            out.append(f"| {SAY[r]} | {cell(c['stats'])} | {seeds(c)} | {parts} | {each:.1f} | {marks(c)} | **{c['verdict']}**{'' if r in JUDGED else '（記述）'} |")
        out.append("")
    else:
        out += ["- まだない。", ""]
    out += ["### H96-K：間引かないときの得に対する割合", ""]
    if there and RR.whole(got["full"], ("FM", which), ids):
        gains = lambda files: mean_of(RR.savings(files, which))                          # noqa: E731
        full = gains(got["full"])
        k = {r: kept(gains(got["thin"][r]), full) for r in there}
        out += [f"- 間引かないとき：{cell(stats(list(full.values())))}%。", *(f"- {SAY[r]}：k = {v['k']:.3f} ± {v['se']:.3f}。" for r, v in k.items())]
        if all(r in k for r in JUDGED):
            out.append(f"- 読み：**{reading([k[r]['k'] for r in JUDGED])}**。")
        if JUDGED[0] in k and CONTROL in k:
            a, b = (gains(got["thin"][r]) for r in (CONTROL, JUDGED[0]))
            out.append(f"- 記述：同じ数を無作為に残した対照との差（対照 − 重みの大きい1/2）：{cell(stats([a[s] - b[s] for s in a]))}ポイント。")
        out.append("")
    else:
        out += ["- まだない。", ""]
    out += ["### 記述：ファイル全体（`len(scene.bin)`）と画質（20シーンの平均、λ4e-4）", ""]
    ready = [r for r in there if RR.whole(got["thin"][r], ("F0",), ids)]
    if not ready:
        return out + ["- まだない。", ""]
    out += ["| 残したもの | 個数 | F0（MiB） | 頭（MiB） | 差（%） | PSNR：間引いただけ | PSNR：復号したもの |", "|---|---|---|---|---|---|---|"]

    def row(say: str, files: dict, pictures: dict | None) -> str:
        own = {sid: RR.size(r) for sid, r in files["F0"][SEEDS[0]].items()}
        file = {sid: sum(RR.size(files[which][s][sid]) for s in SEEDS) / len(SEEDS) for sid in own}
        n = len(own)
        psnr = [f"{sum(pictures[s][key]['psnr'] for s in own) / n:.3f}" if pictures else "—" for key in ("uncompressed", MIDDLE)]
        return (f"| {say} | {sum(r['gaussians'] for r in files['F0'][SEEDS[0]].values()) / n / 1e6:.2f}M | {sum(own.values()) * 8 / n / MIB:.2f} | {sum(file.values()) * 8 / n / MIB:.2f} | "
                f"{signed(sum(100 * (file[s] / own[s] - 1) for s in own) / n, 2)} | {psnr[0]} | {psnr[1]} |")

    if RR.whole(got["full"], ("F0", which), ids):
        out.append(row("全部", got["full"], got["full_pictures"]))
    return out + [row(SAY[r], got["thin"][r], got["pictures"][r]) for r in ready] + [""]


def read_back(got: dict) -> list[str]:
    """What another process read of the thinned scenes' files."""
    out = ["### 読み戻し（別のプロセスで復号し、SHA-256で比べる）", "", "| 残したもの | 腕 | seed | 読んだファイル | 書いた側の写しと一致 | FCGSの記号と一致 |", "|---|---|---|---|---|---|"]
    for r in RULES:
        for a, per in got["read"][r].items():
            for s, back in per.items():
                if a != "F0" or s == SEEDS[0]:
                    out.append(f"| {SAY[r]} | {RR.NAMES[a]} | {'—' if a == 'F0' else s} | {len(back)}/{len(got['thin'][r][a][s])} | {sum(bool(v['all_equal']) for v in back.values())} | "
                               f"{sum(bool(v['fcgs_equal']) for v in back.values())} |")
    return [*out, ""] if len(out) > 4 else [*out[:2], "- まだない。", ""]


def block() -> str:
    head, got = ["### 集計（`python -m gsclab.analysis.fcgs_thinned_rates` が自動生成。事前に固定した基準をそのまま当てる）", ""], load()
    if not WAYS.exists():
        return "\n".join([*head, "- E093の判定のあと、腕の名前が決まってから。", "", *read_back(got)]) + "\n"
    return "\n".join([*head, *lines(got, arms(), judged()), *read_back(got)]) + "\n"


def main() -> int:
    text = block()
    replace_block(NOTE, text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
