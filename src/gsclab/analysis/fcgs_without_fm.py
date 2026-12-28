"""E099 (docs/experiments/E099_fcgs_without_fm.md): what the trained context model (FM) is still worth beside a head that reads the scene's own decoded rows.

Stage 1, dev's 20 scenes, the drawn rows (E092's row files, memory R), ideal bits; S(arm) = 100 (1 - bits / FM's bits), four heads with the same training:

                         with FM                                                      without FM (gsclab.fcgs_without_fm)
    without the memory   F   outputs/E092/stage1/R/seed<s>    FAKG.att                F-  outputs/E099/train/seed<s>    FAKG.att-FM
    with the memory      V   outputs/E093/head/seed<s>        VPADKGL.att+AT          V-  outputs/E099/train/seed<s>    VPADKGL.att+AT-FM

    a = S(V) - S(V-), what FM is worth beside the memory (H99-N: against LINE points, by a's mean -+ 2 SE); b = S(F) - S(F-), without it; r = a / b of the scenes' means (H99-R: thirds).

Stage 2, ten held-out scenes, every row: outputs/E099/scenes/seed<s>/results.json, the head without FM as it was trained (`still`) and untaught, learning inside the scene (`fresh`), beside
E093's records of the same scenes. The heads count with the coder's bits, FM with its ideal ones (these records hold no others; it is FM's favour); H99-0 asks E084's criteria 1-3 of S(fresh
without FM).

    python -m gsclab.analysis.fcgs_without_fm
"""
import json
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block
from .fcgs_learning_head import dev_bits, run_of
from .fcgs_posterior_source import SEEDS, STREAMS, cell, criteria, stats

NOTE = NOTES / "E099_fcgs_without_fm.md"
LINE, THIRDS = 0.5, (1 / 3, 2 / 3)
CELLS = {"F": ("E092/stage1/R", "FAKG.att"), "V": ("E093/head", "VPADKGL.att+AT"), "F⁻": ("E099/train", "FAKG.att-FM"), "V⁻": ("E099/train", "VPADKGL.att+AT-FM")}
FRESH = "@head=1e-3+fresh=1+mean=1+replay=3+geo:head=3e-3"
WITHOUT = {"still": CELLS["V⁻"][1], "fresh": CELLS["V⁻"][1] + FRESH}


def dev_rows(root: Path = OUTPUTS) -> dict:
    """{seed: {cell: {scene: [records of the parts' drawn rows]}}} of the seeds whose four heads are all trained; every file holds the same rows (FM's bits agree)."""
    out = {}
    for seed in SEEDS:
        paths = {c: root / folder / f"seed{seed}" / "results.json" for c, (folder, _) in CELLS.items()}
        if all(p.exists() for p in paths.values()):
            got = {p: json.loads(p.read_text())["fcgs"]["dev_rows"] for p in set(paths.values())}
            out[seed] = {c: got[p] for c, p in paths.items()}
            for sid, parts in out[seed]["V"].items():
                for c in CELLS:
                    ours, theirs = (dev_bits(v, "FM") for v in (parts, out[seed][c][sid]))
                    assert abs(ours - theirs) <= 1e-6 * ours, (seed, c, sid, ours, theirs)
    return out


def of_stage(parts: list, stage: int) -> list:
    """The records with one stage's bits only."""
    return [{s: {**p[s], "bits": {k: [v[stage]] for k, v in p[s]["bits"].items()}, "fm0": 0.0} for s in STREAMS} for p in parts]


def saved(per: dict, c: str, streams=STREAMS, stage: int | None = None) -> list[float]:
    """Per dev scene S of a cell in points of FM's bits, the seeds averaged."""
    name, seeds = CELLS[c][1], []
    for got in per.values():
        scenes = {sid: parts if stage is None else of_stage(parts, stage) for sid, parts in got[c].items()}
        seeds.append({sid: 100.0 * (1.0 - dev_bits(p, name, streams) / dev_bits(p, "FM", streams)) for sid, p in scenes.items()})
    return [sum(v[sid] for v in seeds) / len(seeds) for sid in sorted(seeds[0])]


def needed(st: dict) -> str:
    """H99-N's reading of a."""
    low, high = st["mean"] - 2 * st["se"], st["mean"] + 2 * st["se"]
    return "FMは、まだ要る" if low > LINE else "FMは、もう要らない" if high < LINE else "境目にある"


def overlap(r: float) -> str:
    """H99-R's reading of r = a / b."""
    return "記憶を読む頭が、FMの働きの大部分を引き受けた" if r <= THIRDS[0] else "FMと記憶は、別のことを知っている" if r >= THIRDS[1] else "一部を引き受けた"


def stage1_lines(per: dict) -> list[str]:
    out = ["### 段1（devの20シーン、引いた行、理想のビット。FMのビットに対するポイント。平均 ± SE）", ""]
    if not per:
        return out + ["- まだない。", ""]
    kinds = (("主な記号", STREAMS), *((s, (s,)) for s in STREAMS))
    s = {c: [saved(per, c, streams) for _, streams in kinds] for c in CELLS}
    minus = lambda x, y: [[p - q for p, q in zip(u, v)] for u, v in zip(s[x], s[y])]              # noqa: E731
    a, b = minus("V", "V⁻"), minus("F", "F⁻")
    out += [f"- seed：{'、'.join(map(str, per))}。シーン：{len(a[0])}。", "", "| | " + " | ".join(k for k, _ in kinds) + " |", "|---|---|---|---|---|"]
    names = {"F": "F（記憶なし、FMあり）", "V": "V（記憶あり、FMあり）", "F⁻": "F⁻（記憶なし、FMなし）", "V⁻": "V⁻（記憶あり、FMなし）"}
    out += [f"| {names[c]} | " + " | ".join(cell(stats(v)) for v in s[c]) + " |" for c in ("F", "F⁻", "V", "V⁻")]
    out += [f"| a = V − V⁻（記憶があるときの、FMの値打ち） | " + " | ".join(cell(stats(v)) for v in a) + " |",
            f"| b = F − F⁻（記憶がないときの、FMの値打ち） | " + " | ".join(cell(stats(v)) for v in b) + " |"]
    mean = lambda v: sum(v) / len(v)                                                               # noqa: E731
    r = [mean(x) / mean(y) for x, y in zip(a, b)]
    out += ["| r = a / b | " + " | ".join(f"{x:.3f}" for x in r) + " |", ""]
    st = stats(a[0])
    done = "" if len(per) == len(SEEDS) else "（まだseedが1つ。判定は2つ揃ってから）"
    out += [f"- **H99-N**：a = {st['mean']:.3f}、±2 SEは{st['mean'] - 2 * st['se']:.3f}〜{st['mean'] + 2 * st['se']:.3f}（境目は{LINE}）→ **{needed(st)}**{done}。",
            f"- **H99-R**：r = {r[0]:.3f} → **{overlap(r[0])}**{done}。", "", "段（stage）ごと（主な記号。その段のFMのビットに対するポイント）：", ""]
    for t in range(4):
        x = {c: saved(per, c, stage=t) for c in CELLS}
        out.append(f"- 段{t}：a = {cell(stats([p - q for p, q in zip(x['V'], x['V⁻'])]))}、b = {cell(stats([p - q for p, q in zip(x['F'], x['F⁻'])]))}")
    return out + [""]


def runs(root: Path = OUTPUTS) -> dict:
    """{seed: {scene: {stream: {arm: bits}}}} of the seeds with a measurement without FM: "FM" its ideal bits; the coder's of "still", "fresh" (E093's, with FM) and "still⁻", "fresh⁻"."""
    from .fcgs_learning_head import arms as with_fm

    out = {}
    for seed in SEEDS:
        own = run_of(root / "E099" / "scenes" / f"seed{seed}" / "results.json")
        if own is None:
            continue
        theirs = [run_of(root / "E093" / k / f"seed{seed}" / "results.json") or {} for k in ("scenes", "fresh")]
        names = {k: v for k, v in with_fm().items() if k in WITHOUT}
        scenes = {}
        for sid, rec in own.items():
            scenes[sid] = {}
            for s in STREAMS:
                fm = rec[s]["ideal"]["FM"]
                v = {"FM": fm, **{f"{k}⁻": rec[s]["coded"][name] for k, name in WITHOUT.items() if name in rec[s]["coded"]}}
                for run in theirs:
                    if sid in run:
                        assert run[sid][s]["rows"] == rec[s]["rows"] and abs(run[sid][s]["ideal"]["FM"] - fm) <= 1e-6 * fm, (seed, sid, s)
                        v.update({k: run[sid][s]["coded"][name] for k, name in names.items() if name in run[sid][s]["coded"]})
                scenes[sid][s] = v
        out[seed] = scenes
    return out


def stage2_lines(per: dict) -> list[str]:
    out = ["### 段2（学習に使っていない10シーン、全部の行。頭は実際の符号のビット、FMは理想のビット。FMに対する減り、%。平均 ± SE）", ""]
    if not per:
        return out + ["- まだない。", ""]
    arms = [k for k in ("still", "fresh", "still⁻", "fresh⁻") if all(k in rec[s] for run in per.values() for rec in run.values() for s in STREAMS)]
    total = lambda rec, k, streams: sum(rec[s][k] for s in streams)                       # noqa: E731
    cut = lambda k, streams: {seed: {sid: 100.0 * (1 - total(rec, k, streams) / total(rec, "FM", streams)) for sid, rec in run.items()} for seed, run in per.items()}     # noqa: E731
    both = lambda v: [sum(x[sid] for x in v.values()) / len(v) for sid in sorted(next(iter(v.values())))]           # noqa: E731
    names = {"still": "学んだ頭、FMあり", "fresh": "まっさらな頭、FMあり", "still⁻": "学んだ頭、FMなし", "fresh⁻": "まっさらな頭、FMなし"}
    out += [f"- seed：{'、'.join(map(str, per))}。シーン：{len(next(iter(per.values())))}。", "", "| | 主な記号 | fea | feq | geo | シーンあたりのkB |", "|---|---|---|---|---|---|"]
    for k in arms:
        kb = [(total(rec, "FM", STREAMS) - total(rec, k, STREAMS)) / 8e3 for run in per.values() for rec in run.values()]
        out.append(f"| {names[k]} | " + " | ".join(cell(stats(both(cut(k, ss)))) for ss in (STREAMS, *((s,) for s in STREAMS))) + f" | {sum(kb) / len(kb):.0f} |")
    if "fresh⁻" in arms:
        c = criteria(cut("fresh⁻", STREAMS))
        holds = all(c["criteria"][i] for i in ("1", "2", "3"))
        done = "" if len(per) == len(SEEDS) else "（まだseedが1つ。判定は2つ揃ってから）"
        text = "共有の知識がほとんどなくても、シーンの中だけで育つ頭は、外で学習したFMより小さく書ける" if holds else "少なくとも、FMか、学んだ頭のどちらかは要る"
        out += ["", f"- **H99-0**：S(fresh⁻) = {cell(c['stats'])}%、seedごと {' / '.join(f'{m:+.3f}' for m in c['seed_means'].values())}、基準1〜3は"
                + "・".join("○" if c["criteria"][i] else "×" for i in ("1", "2", "3")) + f" → **{text}**{done}。"]
    return out + [""]


def block(root: Path = OUTPUTS) -> str:
    head = ["### 集計（`python -m gsclab.analysis.fcgs_without_fm` が自動生成。事前に固定した基準をそのまま当てる）", ""]
    return "\n".join(head + stage1_lines(dev_rows(root)) + stage2_lines(runs(root))) + "\n"


def main() -> int:
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
