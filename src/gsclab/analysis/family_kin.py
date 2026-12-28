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

from ..family_rows import MEASURED, RANKS, savings, totals
from ..paths import OUTPUTS
from .baselines import NOTES, replace_block
from .fcgs_posterior_source import SEEDS, STREAMS, cell, criteria, stats

ROOT, NOTE = OUTPUTS / "E097" / "rows", NOTES / "E097_family_tree.md"
ENOUGH, HALF = 0.8, 0.5                                                 # the share of the memory's gain that stays without relatives: from here on nearness does nearly all; below this the relatives do most
TIMES = ((0, 1500), (1500, 3000), (3000, 6000), (6000, 9000), (9000, 12000), (12000, 15001))      # steps since which two lines are two (3DGS makes copies in the steps 600 to 14,900)
SAY = {"all": "全部（R）", "no_kin": "親戚なし", "as_far": "親戚なしと同じ遠さの、誰でも", "only_kin": "親戚だけ", "fewer_kin": "親戚を減らす", "fewer_others": "ほかを減らす", "none": "候補なし"}
CLOSE = 0.02                                                            # two distances are near enough: within 2 %
DRAWS = 10000                                                           # of the scenes, for k's interval


# ---------------------------------------------------------------- the registered numbers

def runs(root: Path = ROOT) -> dict:
    """{seed: {scene: gsclab.family_rows' savings}} of the finished runs."""
    out = {}
    for seed in SEEDS:
        f = root / f"seed{seed}" / "results.json"
        if f.exists():
            out[seed] = {sid: v["savings"] for sid, v in json.loads(f.read_text())["kin"]["scenes"].items()}
    return out


def fm_bits(root: Path = ROOT) -> dict:
    """{seed: {scene: {stream, "main": FM's bits}}} of the finished runs."""
    return {seed: {sid: v["fm_bits"] for sid, v in json.loads((root / f"seed{seed}" / "results.json").read_text())["kin"]["scenes"].items()} for seed in runs(root)}


def extra(got: dict, at: str = "main") -> dict:
    """{scene: how many points of FM's bits more the head keeps when as many others go than when relatives go}."""
    return {sid: v[at]["fewer_others"] - v[at]["fewer_kin"] for sid, v in got.items()}


def share_kept(got: dict, at: str = "main") -> float:
    """What stays of the memory's gain without a row's relatives: the scenes' mean gain over no candidates at all, without relatives over with all."""
    mean = {m: sum(v[at][m] for v in got.values()) / len(got) for m in ("all", "no_kin", "none")}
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
    for m in (m for m in MEASURED if all(m in v["main"] for got in per.values() for v in got.values())):
        cells = []
        for at in ("main", *STREAMS):
            v = [sum(per[s][sid][at][m] for s in per) / len(per) for sid in next(iter(per.values()))]
            cells.append(f"{stats(v)['mean']:+.2f}")
        out.append(f"| {SAY[m]} | " + " | ".join(cells) + " |")
    return [*out, ""]


# ---------------------------------------------------------------- beside the registered numbers (asked for by the outside review of 2026-12-28; nothing is judged by them)

def interval(per: dict, at: str = "main", draws: int = DRAWS) -> tuple[float, float]:
    """The 95 % interval of k (the seeds' mean) when the scenes are drawn anew, with replacement."""
    ids = sorted(next(iter(per.values())))
    v = np.array([[[got[i][at][m] for m in ("all", "no_kin", "none")] for i in ids] for got in per.values()])                    # [seeds, scenes, 3]
    mean = v[:, np.random.default_rng(0).integers(len(ids), size=(draws, len(ids)))].mean(2)                                      # [seeds, draws, 3]
    k = ((mean[..., 1] - mean[..., 2]) / (mean[..., 0] - mean[..., 2])).mean(0)
    return tuple(float(q) for q in np.quantile(k, (0.025, 0.975)))


def by_stream(per: dict) -> list[str]:
    """D and k of the main bits and of each stream, with what the scenes say of k."""
    out = ["| 記号 | D（ポイント、正のシーンの数） | k | kの95%区間（シーンを引き直す） | シーンごとのk |", "|---" * 5 + "|"]
    for at in ("main", *STREAMS):
        d = {s: extra(v, at) for s, v in per.items()}
        ids = sorted(next(iter(per.values())))
        k = sum(share_kept(v, at) for v in per.values()) / len(per)
        low, high = interval(per, at)
        each = [sum(share_kept({i: v[i]}, at) for v in per.values()) / len(per) for i in ids]
        crosses = [f"{b}" for b in (HALF, ENOUGH) if low < b < high]
        out.append(f"| {'全体' if at == 'main' else at} | {cell(stats([sum(v[i] for v in d.values()) / len(d) for i in ids]))} | {k:.3f} | {low:.3f}〜{high:.3f}{'（' + '・'.join(crosses) + 'をまたぐ）' if crosses else ''} | "
                   f"{min(each):.3f}〜{max(each):.3f} |")
    return [*out, ""]


def where_it_goes(per: dict, bits: dict) -> list[str]:
    """What reading the candidates brings, in points of FM's main bits (the streams add up to the whole): what is lost because no_kin's candidates are farther away, what because they are no
    relatives, and what stays. bits: {seed: {scene: {stream: FM's bits}}}."""
    steps = [("候補を読む得", "all", "none"), ("・候補が遠くなって失う分", "all", "as_far"), ("・同じ遠さで、親戚がいなくなって失う分", "as_far", "no_kin"), ("・親戚なしで残る分", "no_kin", "none")]
    if any("as_far" not in v["main"] for got in per.values() for v in got.values()):
        steps = [steps[0], ("・親戚なしで失う分", "all", "no_kin"), steps[3]]
    out = ["| FMの主なビットに対するポイント | 全体 | " + " | ".join(STREAMS) + " |", "|---" * 5 + "|"]
    for say, a, b in steps:
        cells = []
        for at in ("main", *STREAMS):
            v = [np.mean([(per[s][i][at][a] - per[s][i][at][b]) * bits[s][i][at] / bits[s][i]["main"] for s in per]) for i in next(iter(per.values()))]
            cells.append(f"{float(np.mean(v)):+.2f}")
        out.append(f"| {say} | " + " | ".join(cells) + " |")
    return [*out, ""]


def ratio_of_gone(v: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """[n] how many candidates went from either memory of the pair, and the mean distance of the relatives that went over that of the others."""
    bits = {k: torch.from_numpy(np.unpackbits(g.numpy(), axis=1)).bool() for k, g in v["gone"].items()}
    d, n = v["d2"].double().sqrt(), bits["fewer_kin"].double().sum(1)
    return n, (d * bits["fewer_kin"]).sum(1) / (d * bits["fewer_others"]).sum(1).clamp_min(1e-30)


def equal_rows(parts: list) -> dict:
    """D on the rows that lost a candidate, and on those of them where the relatives and the others that went are as far away (within CLOSE): {which: {stream: (D, share of the rows)}}."""
    out = {}
    for name, fits in (("gone", lambda v: ratio_of_gone(v)[0] > 0), ("equal", lambda v: (ratio_of_gone(v)[0] > 0) & ((ratio_of_gone(v)[1] - 1).abs() <= CLOSE))):
        t = totals(parts, fits)
        rows = {s: (sum(float((fits(p[s]) & ~p[s]["short"]).sum()) for p in parts), sum(float((~p[s]["short"]).sum()) for p in parts)) for s in STREAMS}
        rows["main"] = tuple(sum(v[k] for v in rows.values()) for k in (0, 1))
        out[name] = {at: (100 * (v["fewer_kin"] - v["fewer_others"]) / v["fm"] if v["fm"] else float("nan"), rows[at][0] / max(rows[at][1], 1)) for at, v in t.items()}
    return out


def neighbours(parts: list, stream: str) -> dict:
    """A relative and another candidate of the same row that follow each other by distance and are as far away (within CLOSE), each in one pair at most: the mean of their weights and of their difference
    from the row, relatives over others, and the ratio of the distances themselves."""
    num, den, count, rows = dict.fromkeys(("weights", "far", "d"), 0.0), dict.fromkeys(("weights", "far", "d"), 0.0), 0, 0
    for p in parts:
        v = p[stream]
        ok = (v["since"] > -2).all(1) & ~v["short"]
        kin, d = v["since"][ok] >= 0, v["d2"][ok].double().sqrt()
        x = {"weights": v["weights"][ok].double(), "far": v["far"][ok].double(), "d": d}
        used = torch.zeros(len(d), dtype=torch.bool)                    # the nearer one of the next pair is taken already
        rows += len(d)
        for i in range(kin.shape[1] - 1):
            take = (kin[:, i] != kin[:, i + 1]) & (d[:, i + 1] <= d[:, i] * (1 + CLOSE)) & ~used
            used = take
            count += int(take.sum())
            first = kin[:, i] & take                                    # the relative is the nearer one
            for k, t in x.items():
                a, b = t[:, i], t[:, i + 1]
                num[k] += float(a[first].sum() + b[take & ~first].sum())
                den[k] += float(b[first].sum() + a[take & ~first].sum())
    return {**{k: num[k] / den[k] if den[k] else float("nan") for k in num}, "pairs": count / max(rows, 1)}


def sensitivity(parts: list) -> list[str]:
    """What the relatives' likeness and their worth look like where the distances are equal."""
    d, out = equal_rows(parts), ["| 距離をそろえた比べ | 全体 | " + " | ".join(STREAMS) + " |", "|---" * 5 + "|"]
    for name, say in (("gone", "D：候補を除いた行だけ"), ("equal", f"D：そのうち、除いた2組の距離の差が{100 * CLOSE:.0f}%以内の行だけ")):
        out.append(f"| {say} | " + " | ".join(f"{d[name][at][0]:+.2f}（行の{100 * d[name][at][1]:.0f}%）" for at in ("main", *STREAMS)) + " |")
    near = {s: neighbours(parts, s) for s in STREAMS}
    for k, say in (("weights", "写し元の重み"), ("far", "行との違い"), ("d", "距離")):
        out.append(f"| 距離が{100 * CLOSE:.0f}%以内で隣り合う、親戚とほかの候補の比：{say} | | " + " | ".join(f"{near[s][k]:.3f}" for s in STREAMS) + " |")
    out.append("| 1行あたりの、そのような組の数 | | " + " | ".join(f"{near[s]['pairs']:.1f}" for s in STREAMS) + " |")
    left_out = {s: (sum(int(p[s]["short"].sum()) for p in parts), sum(len(p[s]["short"]) for p in parts)) for s in STREAMS}
    out += ["", "- 数に入れなかった行（`short`）：" + "、".join(f"{s} {a}/{b}" for s, (a, b) in left_out.items()) + "。"]
    if all("looks" in p[s] and "as_far" in p[s]["looks"] for p in parts for s in STREAMS):
        cells = []
        for s in STREAMS:
            looks = {m: torch.cat([p[s]["looks"][m][(p[s]["since"] > -2).all(1) & ~p[s]["short"]] for p in parts]).double() for m in ("all", "no_kin", "as_far")}
            mean = {m: t.mean(0) for m, t in looks.items()}
            cells.append(f"{s} 距離{mean['no_kin'][0] / mean['all'][0]:.2f}倍・{mean['as_far'][0] / mean['all'][0]:.2f}倍、親戚{mean['all'][1]:.1f}個・0個・{mean['as_far'][1]:.1f}個")
        out.append("- 候補64個の平均の距離（`all`に対する`no_kin`・`as_far`の比）と、そのうちの親戚の数（`all`・`no_kin`・`as_far`）：" + "、".join(cells) + "。")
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
    out += ["記号の種類ごと（記述）：", "", *by_stream(per), "読む得の内訳（記述）：", "", *where_it_goes(per, fm_bits())]
    for seed in per:
        files = sorted((ROOT / f"seed{seed}").glob("*.pt"))
        parts = load_parts(files)
        out += [f"候補の中身（記述。seed {seed}）：", "", *described(parts), *sensitivity(parts)]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        for f in argv:
            print(f"== {Path(f).stem}")
            parts = load_parts([f])
            t, one = totals(parts), {0: {"it": savings(parts)}}
            print("\n".join([*table(one), *where_it_goes(one, {0: {"it": {at: v["fm"] for at, v in t.items()}}}), *described(parts), *sensitivity(parts)]))
        return 0
    text = block()
    replace_block(NOTE, text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
