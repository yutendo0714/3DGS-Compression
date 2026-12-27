"""E096 (docs/experiments/E096_fcgs_thinned_scenes.md): E093's head on thinned scenes (gsclab.thinned_scenes: every fifth scene of FCGS's test list, half or a quarter of its Gaussians), at 4e-4.

  outputs/E096/scenes/<rule>/seed<s>/results.json        gsclab.fcgs_final mode=scenes: FM (coded under the memory's name, "R"), still, learning
  outputs/E096/base/<rule>/results.json                  gsclab.fcgs_base_bits: FCGS itself and what every arm writes alike
  outputs/E096/quality/<rule>/results.json               gsclab.fcgs_rate_quality: the pictures
  outputs/E094/stage2/lmb0.0004/seed<s>/results.json     the same arms on the whole scenes; outputs/E069/.../F0 and outputs/E094/quality/official: FCGS itself and the pictures there

    python -m gsclab.analysis.fcgs_thinned_rates            # the note's block"""
import math
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block
from .fcgs_combined_rates import BASE, MIB, MIDDLE, WAYS, main_bits, scenes_of, signed
from .fcgs_posterior_source import SEEDS, STREAMS, cell, criteria, stats
from .fcgs_standard_rates import CARRIES, PARTLY, arms, judged, marks, mean_of, savings, seeds

NOTE = NOTES / "E096_fcgs_thinned_scenes.md"
E069, E094, E096 = OUTPUTS / "E069" / "test", OUTPUTS / "E094", OUTPUTS / "E096"
SET, JUDGED, CONTROL = "official/5", ("top0.5", "top0.25"), "random0.5"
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
    per = lambda folder: {s: v for s in SEEDS if (v := scenes_of(folder / f"seed{s}" / "results.json", "scenes"))}      # noqa: E731
    got = {"thin": {r: per(root / "scenes" / r) for r in RULES}, "base": {r: scenes_of(root / "base" / r / "results.json", "scenes") for r in RULES},
           "pictures": {r: scenes_of(root / "quality" / r / "results.json", "scenes") for r in RULES}, "full": per(whole / "stage2" / f"lmb{MIDDLE}"),
           "full_base": scenes_of(E069 / f"lmb{MIDDLE}" / "F0" / "results.json", "test"), "full_pictures": scenes_of(whole / "quality" / "official" / "results.json", "scenes")}
    ids = next((set(next(iter(v.values()))) for v in got["thin"].values() if v), set())
    for key in ("full_base", "full_pictures"):
        got[key] = {s: got[key][s] for s in ids if s in got[key]} if got[key] else None
    got["full"] = {seed: {s: run[s] for s in ids if s in run} for seed, run in got["full"].items()}
    return got


def lines(got: dict, names: dict, which: str) -> list[str]:
    head, there = names[which], [r for r in RULES if len(got["thin"][r]) == len(SEEDS)]
    out = [f"判定する腕：`{head}`。残した割合1の値は、E094の同じ20シーン。", "", "### H96-T：頭 vs FM（主な記号の実バイト、20シーン）", ""]
    if there:
        out += ["| 残したもの | 節約（%） | seedごとの平均 | fea | feq | geo | FMのビット/個 | 1 | 2 | 3 | 4 | 読み |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in there:
            c = criteria(savings(got["thin"][r], head, BASE))
            parts = " | ".join(cell(stats(list(mean_of(savings(got["thin"][r], head, BASE, None, (s,))).values()))) for s in STREAMS)
            one = got["thin"][r][SEEDS[0]].values()
            each = sum(main_bits(v, "coded", BASE) / v["gaussians"] for v in one) / len(one)
            out.append(f"| {SAY[r]} | {cell(c['stats'])} | {seeds(c)} | {parts} | {each:.1f} | {marks(c)} | **{c['verdict']}**{'' if r in JUDGED else '（記述）'} |")
        out.append("")
    else:
        out += ["- まだない。", ""]
    out += ["### H96-K：間引かないときの得に対する割合", ""]
    ids = set(next(iter(got["thin"][there[0]].values()))) if there else set()
    if there and len(got["full"]) == len(SEEDS) and all(set(v) == ids for v in got["full"].values()):
        full = mean_of(savings(got["full"], head, BASE))
        k = {r: kept(mean_of(savings(got["thin"][r], head, BASE)), full) for r in there}
        out += [f"- 間引かないとき：{cell(stats(list(full.values())))}%。", *(f"- {SAY[r]}：k = {v['k']:.3f} ± {v['se']:.3f}。" for r, v in k.items())]
        if all(r in k for r in JUDGED):
            out.append(f"- 読み：**{reading([k[r]['k'] for r in JUDGED])}**。")
        if JUDGED[0] in k and CONTROL in k:
            a, b = (mean_of(savings(got["thin"][r], head, BASE)) for r in (CONTROL, JUDGED[0]))
            out.append(f"- 記述：同じ数を無作為に残した対照との差（対照 − 重みの大きい1/2）：{cell(stats([a[s] - b[s] for s in a]))}ポイント。")
        out.append("")
    else:
        out += ["- まだない。", ""]
    out += ["### 記述：ファイル全体と画質（20シーンの平均、λ4e-4）", ""]
    ready = [r for r in there if got["base"][r]]
    if not ready:
        return out + ["- まだない。", ""]
    out += ["| 残したもの | 個数 | F0（MiB） | 頭（MiB） | 差（%） | PSNR：間引いただけ | PSNR：復号したもの |", "|---|---|---|---|---|---|---|"]

    def row(say: str, runs: dict, base: dict, pictures: dict | None) -> str:
        own = {s: sum(b["side"].values()) + main_bits(b) for s, b in base.items()}
        file = {s: sum(b["side"].values()) + sum(main_bits(run[s], "coded", head) for run in runs.values()) / len(runs) for s, b in base.items()}
        n = len(own)
        psnr = [f"{sum(pictures[s][key]['psnr'] for s in own) / n:.3f}" if pictures else "—" for key in ("uncompressed", MIDDLE)]
        return (f"| {say} | {sum(b['gaussians'] for b in base.values()) / n / 1e6:.2f}M | {sum(own.values()) / n / MIB:.2f} | {sum(file.values()) / n / MIB:.2f} | "
                f"{signed(sum(100 * (file[s] / own[s] - 1) for s in own) / n, 2)} | {psnr[0]} | {psnr[1]} |")

    if len(got["full"]) == len(SEEDS) and got["full_base"]:
        out.append(row("全部", got["full"], got["full_base"], got["full_pictures"]))
    return out + [row(SAY[r], got["thin"][r], got["base"][r], got["pictures"][r]) for r in ready] + [""]


def block() -> str:
    head = ["### 集計（`python -m gsclab.analysis.fcgs_thinned_rates` が自動生成。事前に固定した基準をそのまま当てる）", ""]
    if not WAYS.exists():
        return "\n".join(head + ["- E093の判定のあと、腕の名前が決まってから。", ""]) + "\n"
    return "\n".join(head + lines(load(), arms(), judged())) + "\n"


def main() -> int:
    text = block()
    replace_block(NOTE, text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
