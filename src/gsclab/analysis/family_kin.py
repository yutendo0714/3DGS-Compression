"""E097's block (docs/experiments/E097_family_tree.md): is what the memory of decoded rows brings owed to a row's relatives, or to near rows whoever they are? From gsclab.family_rows' files.

    python -m gsclab.analysis.family_kin            the note's block (the registered criteria, then the descriptions)
    python -m gsclab.analysis.family_kin <file.pt> ...      the descriptions of single scenes, printed
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from ..family_rows import MEASURED, RANKS
from ..paths import OUTPUTS
from .baselines import NOTES, replace_block
from .fcgs_posterior_source import SEEDS, STREAMS, cell, criteria, stats

ROOT, NOTE = OUTPUTS / "E097" / "rows", NOTES / "E097_family_tree.md"
ENOUGH, HALF = 0.8, 0.5                                                 # the share of the memory's gain that stays without relatives: from here on nearness does nearly all; below this the relatives do most
TIMES = ((0, 1500), (1500, 3000), (3000, 6000), (6000, 9000), (9000, 12000), (12000, 15001))      # steps since which two lines are two (3DGS makes copies in the steps 600 to 14,900)
SAY = {"all": "全部（R）", "no_kin": "親戚なし", "only_kin": "親戚だけ", "fewer_kin": "親戚を減らす", "fewer_others": "ほかを減らす", "none": "候補なし"}


# ---------------------------------------------------------------- the registered numbers

def runs(root: Path = ROOT) -> dict:
    """{seed: {scene: gsclab.family_rows' savings}} of the finished runs."""
    out = {}
    for seed in SEEDS:
        f = root / f"seed{seed}" / "results.json"
        if f.exists():
            out[seed] = {sid: v["savings"] for sid, v in json.loads(f.read_text())["kin"]["scenes"].items()}
    return out


def extra(got: dict, at: str = "main") -> dict:
    """{scene: how many points of FM's bits more the head keeps when as many others go than when relatives go}."""
    return {sid: v[at]["fewer_others"] - v[at]["fewer_kin"] for sid, v in got.items()}


def share_kept(got: dict, at: str = "main") -> float:
    """What stays of the memory's gain without a row's relatives: the scenes' mean gain over no candidates at all, without relatives over with all."""
    mean = {m: sum(v[at][m] for v in got.values()) / len(got) for m in MEASURED}
    return (mean["no_kin"] - mean["none"]) / (mean["all"] - mean["none"])


def reading(k: float) -> str:
    return "近さだけで、ほぼ足りる" if k >= ENOUGH else "親戚が、得の大部分を持つ" if k < HALF else "両方が効く"


def verdict_lines(per: dict) -> list[str]:
    if set(per) != set(SEEDS):
        return [f"- まだない（seed {', '.join(str(s) for s in SEEDS if s not in per)}が残っている）。", ""]
    j = criteria({s: extra(v) for s, v in per.items()})
    ks = {s: share_kept(v) for s, v in per.items()}
    k = sum(ks.values()) / len(ks)
    holds = all(j["criteria"][c] for c in "123")
    return [f"- **H97-K**（同じ順位から同じ数を除くと、親戚を除いたほうが損をするか）：差 {cell(j['stats'])}ポイント、どの1シーンを除いても{j['stats']['loo_min']:+.3f}以上、seedごとに"
            + "・".join(f"{m:+.3f}" for m in j["seed_means"].values()) + f" → **{'成り立つ' if holds else '成り立たない'}**。",
            f"- **H97-N**（親戚を1つも読まないときに残る、記憶の得の割合）：k = {k:.3f}（seedごとに" + "・".join(f"{v:.3f}" for v in ks.values()) + f"） → **{reading(k)}**。", ""]


def table(per: dict) -> list[str]:
    """The savings of the six memories, seeds and scenes averaged, by stream."""
    out = ["| 記憶 | 全体 | " + " | ".join(STREAMS) + " |", "|---" * 5 + "|"]
    for m in MEASURED:
        cells = []
        for at in ("main", *STREAMS):
            v = [sum(per[s][sid][at][m] for s in per) / len(per) for sid in next(iter(per.values()))]
            cells.append(f"{stats(v)['mean']:+.2f}")
        out.append(f"| {SAY[m]} | " + " | ".join(cells) + " |")
    return [*out, ""]


# ---------------------------------------------------------------- what the candidates looked like

def shares(parts: list, stream: str) -> dict:
    """Of the 64 candidates of the rows that have any: the share of relatives, in all and by range of ranks; the share of the rows without a relative among them; when the relatives' lines parted."""
    since = torch.cat([p[stream]["since"][(p[stream]["since"] > -2).all(1)] for p in parts])
    kin = since >= 0
    return {"kin": kin.double().mean().item(), "ranks": [kin[:, a:b].double().mean().item() for a, b in RANKS], "without": (~kin.any(1)).double().mean().item(),
            "times": [((since >= a) & (since < b)).double().sum().item() / max(int(kin.sum()), 1) for a, b in TIMES]}


def beside(parts: list, stream: str, what: str, times: tuple = TIMES) -> list:
    """The mean of `what` ("weights" or "far") over the candidates that are relatives, for all of them and by the time since which the lines are two, over the mean of the row's other candidates in
    the same range of ranks: [(ratio, share of the candidates that count)]. In every row and range as many pairs count as there are of the rarer kind."""
    out = []
    for span in ((0, 1 << 14), *times):
        num = den = count = every = 0.0
        for p in parts:
            v = p[stream]
            ok = (v["since"] > -2).all(1)
            since, x = v["since"][ok], v[what][ok].double()
            kin, other = (since >= span[0]) & (since < span[1]), since == -1
            every += kin.numel()
            for a, b in RANKS:
                k, o = kin[:, a:b], other[:, a:b]
                nk, no = k.sum(1).double(), o.sum(1).double()
                m = torch.minimum(nk, no)
                num += (m * (x[:, a:b] * k).sum(1) / nk.clamp_min(1)).sum().item()
                den += (m * (x[:, a:b] * o).sum(1) / no.clamp_min(1)).sum().item()
                count += m.sum().item()
        out.append((num / den if den else float("nan"), count / max(every, 1)))
    return out


def matched(parts: list, stream: str) -> dict:
    """How well the pair of memories is matched: the mean number of candidates that go, and the mean distance of those that went, relatives over others."""
    n = far_kin = far_others = 0.0
    for p in parts:
        v = p[stream]
        bits = {k: torch.from_numpy(np.unpackbits(g.numpy(), axis=1)).bool() for k, g in v["gone"].items()}
        d = v["d2"].double().sqrt()
        n += bits["fewer_kin"].double().sum(1).mean().item() / len(parts)
        far_kin += (d * bits["fewer_kin"]).sum().item()
        far_others += (d * bits["fewer_others"]).sum().item()
    return {"gone": n, "distance": far_kin / far_others if far_others else float("nan")}


def described(parts: list) -> list[str]:
    """The descriptions of one or several scenes' rows (gsclab.family_rows.measured's parts)."""
    span = [f"{a + 1}〜{b}" for a, b in RANKS]
    out = ["| 候補64個のうちの親戚 | 全部 | " + " | ".join(span) + " | 親戚が1つもない行 |", "|---" * (len(RANKS) + 3) + "|"]
    of = {s: shares(parts, s) for s in STREAMS}
    out += [f"| {s} | {100 * of[s]['kin']:.1f}% | " + " | ".join(f"{100 * v:.0f}%" for v in of[s]["ranks"]) + f" | {100 * of[s]['without']:.1f}% |" for s in STREAMS]
    when = [f"{a}〜{min(b, 15000)}" for a, b in TIMES]
    out += ["", "| 同じ順位の、ほかの候補に対する比 | 親戚の全部 | " + " | ".join(f"分かれたのが{w}歩" for w in when) + " |", "|---" * (len(TIMES) + 2) + "|"]
    for what, say in (("weights", "写し元の重み"), ("far", "行との違い")):
        out += [f"| {s}：{say} | " + " | ".join(f"{r:.2f}（{100 * c:.1f}%）" for r, c in beside(parts, s, what)) + " |" for s in STREAMS]
    pair = {s: matched(parts, s) for s in STREAMS}
    out += ["", "- 対の2つの記憶から除いた候補：1行あたり" + "、".join(f"{s} {pair[s]['gone']:.1f}個（距離の比 {pair[s]['distance']:.3f}）" for s in STREAMS) + "。", ""]
    return out


# ---------------------------------------------------------------- the note

def load_parts(paths: list) -> list:
    return [p for f in paths for p in torch.load(f, weights_only=True, map_location="cpu")]


def block() -> str:
    head = ["### 集計（`python -m gsclab.analysis.family_kin` が自動生成。事前に固定した基準をそのまま当てる）", ""]
    per = runs()
    if not per:
        return "\n".join([*head, "- まだない。", ""]) + "\n"
    out = [*head, *verdict_lines(per), "FMの主なビットから減った割合（%。シーンとseedの平均）：", "", *table(per)]
    for seed in per:
        files = sorted((ROOT / f"seed{seed}").glob("*.pt"))
        out += [f"候補の中身（記述。seed {seed}）：", "", *described(load_parts(files))]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        for f in argv:
            print(f"== {Path(f).stem}")
            print("\n".join(described(load_parts([f]))))
        return 0
    text = block()
    replace_block(NOTE, text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
