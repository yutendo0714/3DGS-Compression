"""E093 (docs/experiments/E093_fcgs_learning_head.md): the final head of E092's line, still and going on learning on the scene's own decoded rows while the scene is
decoded (gsclab.fcgs_replay), on the scenes held out (heldout100f):

  outputs/E093/head/seed<s>/results.json       gsclab.fcgs_refined_train: the final head's two forms on the drawn rows of dev's scenes, from which the note's rule picks one (`chosen_form`)
  outputs/E093/scenes/seed<s>/results.json     gsclab.fcgs_final mode=scenes: per scene and stream the "ideal" and "coded" bits of every row under FM, the memory's own mixture
                                               and the arms of configs/fcgs/e093_scenes.yaml (`runs`: what the arm is here -> its name)
  outputs/E093/fresh/seed<s>/results.json      the untaught head, if it was measured on its own, on every n-th scene of the set (scene_set=heldout100f/<n>): its comparisons are on these scenes
  outputs/E092/stage2/<R|M>/seed<s>/results.json   E092's full head and E084's M on the same scenes (H93-H's reference; the description against M)
  outputs/E093/rapid/lmb0.0004/<still|learning|fresh>_seed<s>/encode/results.json   the same three arms' real files of one codec (gsclab.fcgs_rapid): once both seeds have every scene, H93-S and what
                                               stands beside it are read on them (the note's addendum on real files), and the counted bits of the untaught head only check them

The criteria are E084-E092's (fcgs_posterior_source.criteria) on the main symbols' coder's bits: per scene s_i = 100 (B_ref - B_arm) / B_ref, the two seeds averaged;
1. mean(s) > 2 SE(s); 2. every leave-one-out mean > 0; 3. each seed's mean > 0; 4. mean(s) >= 0.5 % (1-3 alone: "a small effect").

    python -m gsclab.analysis.fcgs_learning_head            # the note's block
    python -m gsclab.analysis.fcgs_learning_head arms       # what the queue measures: `runs` with the form that the rule picks in the place of "{head}"
    python -m gsclab.analysis.fcgs_learning_head e094       # after both seeds: configs/fcgs/e094_scenes.yaml, E094's head and arms by its addendum's table
"""
import json
import math
import sys
from pathlib import Path

import yaml

from ..paths import CONFIGS, OUTPUTS
from . import fcgs_rapid_rates as RR
from .baselines import NOTES, replace_block
from .fcgs_posterior_source import SEEDS, STREAMS, cell, criteria, stats

NOTE = NOTES / "E093_fcgs_learning_head.md"
ROOT = OUTPUTS / "E093"
CONFIG = CONFIGS / "fcgs" / "e093_scenes.yaml"      # (not e093.yaml: the head's training goes on after a pause only if its config is the very same)
E092_FULL = "EPADKGL.att"
FORMS = ("VPADKGL.att+AT", "EPADKGL.att+AT")    # the final head: candidates read by their symbols alone, or with FM's errors kept beside them
FILED = {a: f"{a}, file" for a in ("still", "learning", "fresh")}           # what an arm's bytes in the rapid codec's files are called beside its counted bits
AGREE = 0.1                                     # points between the two ways of measuring H93-S, on the scenes that have both: farther apart and the counted bits stay its measure
NEAR = 0.05                                     # the first unless seed 0's takes off less than the second's by more than this, in points of FM's bits on dev's drawn rows
# name, the arm (its part in `runs`), what it is compared with, what that asks
HYPOTHESES = (("H93-L", "learning", "still", "復号しながらの学びを止める"), ("H93-S", "learning", "fresh", "ほかのシーンで学んでいない頭から始める"),
              ("H93-Q", "quick", "still", "歩数を絞った学びも止める"), ("H93-N", "learning", "quick", "学ぶ歩数を、行の数の対数にとどめる"),
              ("H93-H", "still", "E092", "probe 18の部品を抜く（E092の全部入り）"))


def dev_bits(parts: list, name: str, streams=STREAMS) -> float:
    """The ideal bits of a dev scene from its parts' drawn rows, every stream's scaled to all rows of the part (`fm0`: the drawn rows that FM codes alone, the same for every arm)."""
    return sum((sum(p[s]["bits"][name]) + p[s].get("fm0", 0.0)) * p[s]["part_rows"] / p[s]["drawn"] for p in parts for s in streams)


def dev_savings(path: Path, name: str, streams=STREAMS) -> list[float]:
    """Per dev scene what a form of the final head takes off FM, in points of FM's bits."""
    scenes = json.loads(path.read_text())["fcgs"]["dev_rows"]
    return [100.0 * (1.0 - dev_bits(p, name, streams) / dev_bits(p, "FM", streams)) for p in scenes.values()]


def chosen_form(root: Path = ROOT) -> str:
    """The note's rule, on seed 0 for both seeds."""
    symbols, errors = (sum(v) / len(v) for v in (dev_savings(root / "head" / "seed0" / "results.json", name) for name in FORMS))
    return FORMS[0] if symbols >= errors - NEAR else FORMS[1]


def arms(config: Path = CONFIG, root: Path = ROOT) -> dict:
    """What an arm of the held-out scenes is here -> its name, with the form of the head that the rule picks in the place of "{head}"."""
    named = yaml.safe_load(config.read_text())["runs"]
    form = chosen_form(root) if any("{head}" in v for v in named.values()) else ""
    return {k: v.replace("{head}", form) for k, v in named.items()}


def head_lines(root: Path = ROOT) -> list[str]:
    """The final head's two forms on dev (description, and the rule's choice)."""
    out = []
    for seed in SEEDS:
        path = root / "head" / f"seed{seed}" / "results.json"
        if path.exists():
            v = {name: dev_savings(path, name) for name in FORMS}
            out += [f"| {seed} | {name} | {cell(stats(v[name]))} | " + " | ".join(cell(stats(dev_savings(path, name, (s,)))) for s in STREAMS) + " |" for name in FORMS]
            out.append(f"| {seed} | 差（{FORMS[0]} − {FORMS[1]}） | {cell(stats([a - b for a, b in zip(*v.values())]))} | | | |")
    if not (root / "head" / "seed0" / "results.json").exists():
        return out
    return ["頭の形（devの20シーンの引いた行、理想のビット。FMのビットに対する減り、%）：", "", "| seed | 形 | 主な記号 | fea | feq | geo |", "|---|---|---|---|---|---|", *out, "",
            f"登録の規則（seed 0で、V ≥ E − {NEAR}ならV）で選んだ形：**{chosen_form(root)}**。", ""]


def run_of(path: Path) -> dict | None:
    return json.loads(path.read_text())["fcgs"]["scenes"] if path.exists() else None


def runs(root: Path = ROOT, e092: Path = OUTPUTS / "E092" / "stage2") -> dict:
    """{seed: {scene: {stream: {"rows", "ideal": {arm: bits}, "coded": {...}}, "gaussians", ...}}} of the seeds that are measured, with E092's full head ("E092") and M put
    beside this run's arms where E092 has measured the scene on the same rows, and the untaught head's bits on the scenes it was measured on."""
    out = {}
    for seed in SEEDS:
        own = run_of(root / "scenes" / f"seed{seed}" / "results.json")
        if own is None:
            continue
        for name, folder, theirs in (("E092", "R", E092_FULL), ("M", "M", "M")):
            other = run_of(e092 / folder / f"seed{seed}" / "results.json") or {}
            for sid, rec in own.items():
                for s in STREAMS:
                    if sid in other:
                        assert other[sid][s]["rows"] == rec[s]["rows"], (seed, sid, s)
                        for kind in ("ideal", "coded"):
                            rec[s][kind][name] = other[sid][s][kind][theirs]
        for sid, rec in (run_of(root / "fresh" / f"seed{seed}" / "results.json") or {}).items():
            for s in STREAMS:
                assert rec[s]["rows"] == own[sid][s]["rows"] and abs(rec[s]["ideal"]["FM"] - own[sid][s]["ideal"]["FM"]) <= 1e-6 * own[sid][s]["ideal"]["FM"], (seed, sid, s)
                for kind in ("ideal", "coded"):
                    own[sid][s][kind].update({a: b for a, b in rec[s][kind].items() if a not in own[sid][s][kind]})
        put_files(own, {a: per[seed] for a, per in RR.load(RR.MIDDLE, root / "rapid").items() if a in FILED and seed in per})
        out[seed] = own
    return out


def put_files(run: dict, files: dict) -> None:
    """{arm: {scene: record of its file}} beside the counted bits of `run`: a stream's bits are its bytes, with its share (by size) of what a file spends for the three together, so that they add up to
    the main symbols of gsclab.analysis.fcgs_rapid_rates (MAIN)."""
    for arm, scenes in files.items():
        for sid, rec in scenes.items():
            assert rec["gaussians"] == run[sid]["gaussians"], (arm, sid)
            share = RR.size(rec, RR.MAIN) / RR.size(rec, STREAMS)
            for s in STREAMS:
                run[sid][s]["coded"][FILED[arm]] = 8.0 * rec["ledger"][s] * share


KERNELS = {"fcgs_fused": "新"}                    # how a scene was calculated (docs/experiments/E098_fcgs_times.md, 2026-12-28): in few large kernels; anything else is the plain form


def forms(path: Path) -> dict:
    """{scene: "前" or "新"}: the form that measured it, as gsclab.analysis.scenes_joined left it in the result; a result that was never joined is the plain form's."""
    if not path.exists():
        return {}
    d = json.loads(path.read_text())["fcgs"]
    given = {s: KERNELS.get(part["module"].rpartition(".")[2], "前") for part in d.get("joined", ()) for s in part["scenes"]}
    return {s: given.get(s, "前") for s in d["scenes"]}


def form_lines(per: dict, key: dict, root: Path = ROOT) -> list[str]:
    """The learner's saving apart by the form in which the two arms were measured, a scene of a seed as the unit: whether the change of form on 2026-12-28 shows in what is compared."""
    out = []
    for ref, folder in (("still", "scenes"), ("fresh", "fresh")):
        if not (key.get(ref) and all(has(run, key["learning"], key[ref]) for run in per.values())):
            continue
        groups = {}
        for seed, run in per.items():
            one, other = (forms(root / f / f"seed{seed}" / "results.json") for f in ("scenes", folder))
            for sid, v in savings(run, key[ref], key["learning"]).items():
                if sid in one:
                    groups.setdefault((one[sid], other.get(sid, one[sid])), []).append(v)
        if len(groups) > 1:
            out.append(f"測りの形ごと（learning vs {ref}。形は、learningのrun／{ref}のrun。1つのseedの1シーンを1つと数える）：" + "、".join(f"{a}／{b} {cell(stats(v))}" for (a, b), v in groups.items()) + "。")
    return out


def common(run: dict, *names: str, kind: str = "coded") -> dict:
    """The scenes on which every one of the names was measured (`kind`: in these bits; FM's are counted as ideal ones only)."""
    return {sid: rec for sid, rec in run.items() if all(n in rec[s][kind] for s in STREAMS for n in names)}


def has(run: dict, *names: str) -> bool:
    return len(common(run, *names)) > 1


def total(rec: dict, name: str, kind: str = "coded", streams=STREAMS) -> float:
    return sum(rec[s][kind][name] for s in streams)


def savings(run: dict, ref: str, arm: str, kind: str = "coded", streams=STREAMS) -> dict:
    """{scene: 100 (B_ref - B_arm) / B_ref}, for the scenes that both were measured on and that have rows of the streams."""
    return {sid: 100.0 * (1.0 - total(rec, arm, kind, streams) / total(rec, ref, kind, streams)) for sid, rec in common(run, ref, arm, kind=kind).items() if total(rec, ref, kind, streams) > 0}


def paired(per: dict, ref: str, arm: str, kind: str = "coded", streams=STREAMS) -> list:
    """Per scene the seeds' mean saving."""
    values = [savings(run, ref, arm, kind, streams) for run in per.values()]
    return [sum(v[sid] for v in values) / len(values) for sid in sorted(set.intersection(*(set(v) for v in values)))]


def chosen(per: dict, ref: str, arm: str, streams=STREAMS) -> list:
    """Per scene the seeds' mean saving against `ref` if the encoder codes every stream of a scene with the better of the two (a bit a stream says which)."""
    out = []
    for sid in sorted(set.intersection(*(set(run) for run in per.values()))):
        seeds = []
        for run in per.values():
            bits = [(run[sid][s]["coded"][ref], run[sid][s]["coded"][arm]) for s in streams]
            seeds.append(100.0 * (1.0 - sum(min(b) for b in bits) / sum(b[0] for b in bits)))
        out.append(sum(seeds) / len(seeds))
    return out


def by_size(per: dict, ref: str, arm: str, groups: int = 4) -> list[tuple[str, dict]]:
    """The savings of the scenes in `groups` groups of equal number by their Gaussians."""
    first = common(next(iter(per.values())), ref, arm)
    order = sorted(first, key=lambda sid: first[sid]["gaussians"])
    values = {sid: sum(savings(run, ref, arm)[sid] for run in per.values()) / len(per) for sid in order}
    out = []
    for g in range(groups):
        part = order[g * len(order) // groups: (g + 1) * len(order) // groups]
        if part:
            sizes = [first[sid]["gaussians"] / 1e6 for sid in part]
            out.append((f"{min(sizes):.2f}〜{max(sizes):.2f}M", stats([values[sid] for sid in part])))
    return out


def kilobytes(per: dict, ref: str, arm: str, stream: str) -> list[tuple[float, float]]:
    """Per scene (the stream's rows in millions, what `arm` takes off `ref` in the coder's kB, the seeds averaged), from the fewest rows to the most."""
    runs_ = [common(run, ref, arm) for run in per.values()]
    out = [(runs_[0][sid][stream]["rows"] / 1e6, sum(r[sid][stream]["coded"][ref] - r[sid][stream]["coded"][arm] for r in runs_) / len(runs_) / 8e3) for sid in runs_[0] if all(sid in r for r in runs_)]
    return sorted(out)


def straight(x: list, y: list) -> tuple[float, float, float]:
    """(a, b, R^2) of y = a + b x by least squares."""
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxx, syy, sxy = sum((u - mx) ** 2 for u in x), sum((v - my) ** 2 for v in y), sum((u - mx) * (v - my) for u, v in zip(x, y))
    b = sxy / sxx if sxx > 0 else 0.0
    return my - b * mx, b, sxy ** 2 / (sxx * syy) if sxx > 0 and syy > 0 else float("nan")


def kilobyte_lines(per: dict, key: dict, arm: str, ref: str, groups: int = 4) -> list[str]:
    """The registration's description (2026-12-28 01:05): the differences in kB against the stream's rows, and how much of their spread the rows alone explain."""
    out = ["", f"{arm}が{ref}より少ないkB（符号器のビット、seedの平均）を、streamの行の数に対して：", "",
           "| stream | シーンの平均（kB） | 行の少ない組から多い組へ（100万行 → kB） | 直線 a + b × 100万行（kB） | そのR² | log2(行の数)の直線のR² |", "|---|---|---|---|---|---|"]
    signed = lambda x, n: f"{x:+.{n}f}".replace("-", "−")                # noqa: E731
    for s in STREAMS:
        v = [(n, kb) for n, kb in kilobytes(per, key[ref], key[arm], s) if n > 0]
        parts = [v[g * len(v) // groups: (g + 1) * len(v) // groups] for g in range(groups)]
        mean = lambda part, i: sum(x[i] for x in part) / len(part)      # noqa: E731
        a, b, r2 = straight([x[0] for x in v], [x[1] for x in v])
        by_log = straight([math.log2(x[0]) for x in v], [x[1] for x in v])[2]
        out.append(f"| {s} | {cell(stats([x[1] for x in v]))} | " + "、".join(f"{mean(q, 0):.2f} → {signed(mean(q, 1), 1)}" for q in parts if q) + f" | {signed(a, 1)} {signed(b, 1)} | {r2:.2f} | {by_log:.2f} |")
    return out


def both_ways(run: dict, key: dict) -> list[float]:
    """Per scene that has the untaught head's counted bits and its file: what `learning` takes off `fresh` in the files, minus what it takes off in the counted bits (points)."""
    files, counted = savings(run, FILED["fresh"], FILED["learning"]), savings(run, key["fresh"], key["learning"])
    return [files[sid] - counted[sid] for sid in sorted(set(files) & set(counted))]


def lines(per: dict, names: dict, root: Path = ROOT) -> list[str]:
    if len(per) < len(SEEDS):
        return ["- seed 0と1の2本が揃ってから。", ""]
    key = {**names, "E092": "E092", "FM": "FM", "M": "M"}
    checked = {seed: both_ways(run, key) for seed, run in per.items() if key.get("fresh")}
    apart = stats([d for v in checked.values() for d in v]) if sum(map(len, checked.values())) > 1 else None
    filed = bool(key.get("fresh")) and all(len(common(run, *FILED.values())) == len(run) for run in per.values()) and (apart is None or abs(apart["mean"]) <= AGREE)
    counted = dict(key)

    def named(arm: str, ref: str) -> dict:
        """The names under which a comparison is read: in the files if it is the untaught head's with another arm of the files and they are there."""
        return {**counted, **FILED} if filed and "fresh" in (arm, ref) and {arm, ref} <= set(FILED) else counted
    out = ["| 仮説 | 比べ（実バイト、全部の行） | シーンごとの節約（%） | seedごとの平均 | 1 | 2 | 3 | 4 | 読み |", "|---|---|---|---|---|---|---|---|---|"]
    for name, arm, ref, asks in HYPOTHESES:
        key = named(arm, ref)
        if (ref == "E092" and names["still"] == E092_FULL) or not (key.get(arm) and key.get(ref)):
            continue                                                    # (the final head is E092's own; an arm the experiment does not have)
        if not all(has(run, key[k]) for run in per.values() for k in (arm, ref)):
            out.append(f"| {name} | {asks} | まだない | | | | | | |")
            continue
        r = criteria({seed: savings(run, key[ref], key[arm]) for seed, run in per.items()})
        marks = ["○" if r["criteria"][c] else "×" for c in ("1", "2", "3", "4")]
        means = " / ".join(f"{m:+.3f}" for m in r["seed_means"].values()).replace("-", "−")
        out.append(f"| {name} | {counted[arm]} vs {counted[ref]}（{asks}{'。実ファイル' if key is not counted else ''}） | {cell(r['stats'])} | {means} | " + " | ".join(marks) + f" | **{r['verdict']}** |")
    out += ["", "記述（読み方には使わない。2つのseedを平均した、シーンごとの節約、%）：", "", "| 比べ | 主な記号 | fea | feq | geo |", "|---|---|---|---|---|"]
    pairs = [("learning", "still"), ("quick", "still"), ("fresh", "still"), ("learning", "fresh"), ("quick", "fresh"), ("learning", "quick"), ("still", "E092"),
             ("learning", "M"), ("still", "M"), ("fresh", "M")]
    for arm, ref in pairs:
        key = named(arm, ref)
        if key.get(arm) and key.get(ref) and key[arm] != key[ref] and all(has(run, key[arm], key[ref]) for run in per.values()):
            out.append(f"| {arm} vs {ref}{'（実ファイル）' if key is not counted else ''} | " + " | ".join(cell(stats(paired(per, key[ref], key[arm], "coded", ss))) for ss in (STREAMS, *((s,) for s in STREAMS))) + " |")
    key = counted
    out += [f"| {arm} vs FM（理想のビット） | " + " | ".join(cell(stats(paired(per, "FM", key[arm], "ideal", ss))) for ss in (STREAMS, *((s,) for s in STREAMS))) + " |"
            for arm in ("still", "learning", "quick", "fresh") if key.get(arm) and all(has(run, key[arm]) for run in per.values())]
    worse = {s: sum(x < 0 for x in paired(per, key["still"], key["learning"], "coded", (s,))) for s in STREAMS}
    out += ["", "符号器が、シーンとstreamごとに、learningとstillの良いほうを選んだとき（1つに1ビット。計算だけ）：stillに対して " + cell(stats(chosen(per, key["still"], key["learning"])))
            + "%。learningのほうが悪いシーンの数：" + "、".join(f"{s} {n}" for s, n in worse.items()) + "。"]
    out += ["", "シーンの大きさごと（learning vs still）：" + "、".join(f"{size} {cell(st)}" for size, st in by_size(per, key["still"], key["learning"])) + "。"]
    if key.get("quick"):
        out += ["シーンの大きさごと（quick vs still）：" + "、".join(f"{size} {cell(st)}" for size, st in by_size(per, key["still"], key["quick"])) + "。"]
    key = named("learning", "fresh")
    if key.get("fresh") and all(has(run, key["fresh"]) for run in per.values()):
        out += ["シーンの大きさごと（learning vs fresh）：" + "、".join(f"{size} {cell(st)}" for size, st in by_size(per, key["fresh"], key["learning"])) + "。"]
        out += kilobyte_lines(per, key, "learning", "fresh")
    key = counted
    if apart:
        out += ["", f"freshの2つの測り方がそろう{sum(map(len, checked.values()))}シーンで、learningがfreshから減らす割合の差（実ファイル − 数えたビット）：{cell(apart)}ポイント"
                f"（±{AGREE}ポイント以内なら、H93-Sは実ファイルで読む）。"]
    out += kilobyte_lines(per, key, "learning", "still")
    out += form_lines(per, key, root)
    ratio = {a: sum(total(rec, key[a]) for run in per.values() for rec in common(run, key[a]).values()) / sum(total(rec, key[a], "ideal") for run in per.values()
             for rec in common(run, key[a]).values()) for a in names if key.get(a) and all(has(run, key[a]) for run in per.values())}
    return out + ["", "実バイト / 理想のビット：" + "、".join(f"{a} {x:.4f}" for a, x in ratio.items()) + "。", ""]


def verdict(per: dict, names: dict, hypothesis: str) -> str:
    """The reading of one of HYPOTHESES, once both seeds hold both of its arms."""
    arm, ref = next((a, b) for name, a, b, _ in HYPOTHESES if name == hypothesis)
    key = {**names, "E092": "E092"}
    assert len(per) == len(SEEDS) and all(has(run, key[arm], key[ref]) for run in per.values()), (hypothesis, "is not measured in both seeds")
    return criteria({seed: savings(run, key[ref], key[arm]) for seed, run in per.items()})["verdict"]


def e094_ways(learns: str, stays: str, config: Path = CONFIG, root: Path = ROOT) -> dict:
    """What E094 measures, by the table of its addendum of 2026-12-27 20:38, which leaves no choice: `learns`, the reading of H93-L (only one that holds makes E094 judge the head that goes on
    learning; the still one is then measured beside it), and `stays`, that of H93-H (one that fails puts E092's full head in the place of the final one)."""
    form = E092_FULL if stays == "成り立たない" else chosen_form(root)
    named = yaml.safe_load(config.read_text())["runs"]
    arms_ = ("still", "learning") if learns == "成り立つ" else ("still",)
    return {"head": form, "judged": arms_[-1], "arms": {k: named[k].replace("{head}", form) for k in arms_}}


def write_e094(path: Path = CONFIGS / "fcgs" / "e094_scenes.yaml") -> str:
    """The file that E094's, E095's and E096's lanes wait for; written once."""
    assert not path.exists(), f"{path} is there already"
    per, names = runs(), arms()
    learns, stays = verdict(per, names, "H93-L"), "成り立つ" if names["still"] == E092_FULL else verdict(per, names, "H93-H")
    text = (f"# E094's head and arms (docs/experiments/E094_fcgs_combined_rates.md, the addendum of 2026-12-27 20:38), written by `python -m gsclab.analysis.fcgs_learning_head e094` from E093's verdict:\n"
            f"# H93-L (goes on learning against still): {learns}; H93-H (the final head against E092's full one): {stays}.\n"
            + yaml.safe_dump(e094_ways(learns, stays), allow_unicode=True, sort_keys=False, width=1000))
    path.write_text(text)
    return text


def block() -> str:
    head = ["### 集計（`python -m gsclab.analysis.fcgs_learning_head` が自動生成。事前に固定した基準をそのまま当てる）", ""]
    return "\n".join(head + head_lines() + lines(runs(), arms())) + "\n"


def main() -> int:
    if sys.argv[1:] == ["arms"]:
        print(json.dumps(arms()))
        return 0
    if sys.argv[1:] == ["e094"]:
        print(write_e094())
        return 0
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
