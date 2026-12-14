"""E073 (docs/experiments/E073_pool_aligned_transfer.md): the pool probe's reports (gsclab.probes.transfer_pool, one
JSON per target in outputs/E073/probe/) as the note's results block, with the note's rules. The targets are E070's six
S runs (SBF, lambda 0.002, codec seed 0; Scaffold-GS stage seed 0 and 1); the sources SBF on A-S128F of twelve DL3DV
scenes. Kept share rho as E070 (gsclab.analysis.transfer_aligned): a ratio of means over a setting's targets, in % of
the file. The rules (fixed before any E073 run existed), on MS (MLP only) with the calibration refitted on the target:
  H73    rho(S4S) >= 1/2: learnt on twelve scenes, the aligned space's mask head moves to other scenes;
  if H73 fails, with delta = rho(N12) - mean(rho(N4a), rho(N4b), rho(N4c)) (160,000 rows each):
  more   delta >= 0.2, delta > the three N4 draws' range and rho(S4S) + delta >= 1/2: a pool three times larger
         (36 DL3DV scenes) is pre-registered; otherwise the line closes in this form.

    python -m gsclab.analysis.transfer_pool
"""
import argparse
import json
from pathlib import Path

from ..dl3dv import E041_SCENES
from ..paths import OUTPUTS, ROOT
from . import transfer_aligned as e070
from .baselines import NOTES, link, read_results, replace_block, wandb_links
from .transfer_aligned import FORM_NAMES, FORMS, HEAD_NAMES, HEADS, num, summary, targets

NOTE = NOTES / "E073_pool_aligned_transfer.md"
REPORTS = OUTPUTS / "E073" / "probe"
SETTINGS = ("S4S", "S4Sin", "S4Sout", "N4a", "N4b", "N4c", "N8a", "N8b", "N8c", "N12")   # gsclab.probes.transfer_pool
SETTING_NAMES = {"S4S": "S4S DL3DVの12シーン", "S4Sin": "S4Sin S128の学習に使った6シーン",
                 "S4Sout": "S4Sout S128の学習に使っていない6シーン", "N12": "N12 12シーン",
                 **{f"N{k}{c}": f"N{k}{c} {k}シーン（{'abc'.index(c) + 1}通り目）" for k in (4, 8) for c in "abc"}}
NEED = 6
SMALL = 0.5
NEAR = (0.4, 0.6)
MORE_DELTA = 0.2
INSIDE = tuple(s[:16] for s in E041_SCENES)   # the six DL3DV scenes S128 was learnt on (E035's first six)


def reports(folder: Path = REPORTS) -> list[dict]:
    out = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
    out = [{**r, **e070.label(r["run"])} for r in out]
    return sorted(out, key=lambda r: (e070.SCENES.index(r["scene"]), r["stage_seed"]))


def complete(rs: list[dict]) -> bool:
    return all(len(targets(rs, s)) == NEED for s in SETTINGS)


def readings(rs: list[dict]) -> dict:
    """The note's rules, once every setting has its six targets."""
    if not complete(rs):
        return {}
    rho = {s: summary(rs, s, "ms")["rho"] for s in SETTINGS}
    n4 = [rho[f"N4{c}"] for c in "abc"]
    delta = rho["N12"] - sum(n4) / len(n4)
    spread = max(n4) - min(n4)
    h73 = rho["S4S"] >= SMALL
    more = (not h73) and delta >= MORE_DELTA and delta > spread and rho["S4S"] + delta >= SMALL
    return {"rho": rho, "H73": h73, "delta": delta, "spread4": spread, "more_scenes": more,
            "near": NEAR[0] <= rho["S4S"] <= NEAR[1]}


def sources_table(rs: list[dict]) -> list[str]:
    """The twelve source runs (from S4S's list), beside E055's O3 on the same scenes."""
    s4s = next((r["S4S"]["sources"] for r in rs if "S4S" in r), [])
    links = wandb_links()
    lines = ["| DL3DVのシーン | S128の学習 | SBF：PSNR | SBF：B | SBF：台帳のmask | SBF：anchor（maskの前 → 後） "
             "| O3（E055）：PSNR | O3：B | W&B |", "|---|---|---|---|---|---|---|---|---|"]
    for source in s4s:
        run = OUTPUTS / source
        scene = run.parent.name
        values = read_results(run / "results.json") if (run / "results.json").exists() else {}
        ledger = json.loads((run / "ledger.json").read_text()) if (run / "ledger.json").exists() else {}
        mask = json.loads((run / "offset_mask_pruning.json").read_text()) if (run / "offset_mask_pruning.json").exists() else {}
        o3 = OUTPUTS / "E055" / "dl3dv" / scene / "orbit_lmb0.002_rotsteps_seed0"
        o3_values = read_results(o3 / "results.json") if (o3 / "results.json").exists() else {}
        o3_size = f"{(o3 / 'scene.bin').stat().st_size:,}" if (o3 / "scene.bin").exists() else "—"
        share = 100.0 * ledger["offset_mask"] / ledger["total"] if ledger else float("nan")
        anchors = f"{mask['old_anchor_count']:,} → {mask['anchor_count']:,}" if mask else "—"
        url = links.get(str(run.relative_to(ROOT)), "")
        lines.append(f"| {scene} | {'中' if scene in INSIDE else '外'} | {num(values.get('PSNR', float('nan')))} "
                     f"| {ledger.get('total', 0):,} | {num(share)}% | {anchors} "
                     f"| {num(o3_values.get('PSNR', float('nan')))} | {o3_size} | {link(url)} |")
    return lines


def r2_table(rs: list[dict], rs70: list[dict]) -> list[str]:
    lines = ["| 設定 | head | 対象の本数 | 基準（台帳かB0） | SELF | 移したhead（そのまま / 合わせ直し） "
             "| 移す損（そのまま / 合わせ直し） | 保つ割合ρ（そのまま / 合わせ直し） | 対象ごとのρの幅（合わせ直し） |",
             "|---|---|---|---|---|---|---|---|---|"]
    rows = [(SETTING_NAMES["S4S"], rs, "S4S", h) for h in HEADS] + [("S3S（E070、比べ）", rs70, "S3S", "ms")]
    for name, source, setting, head in rows:
        raw, cal = (summary(source, setting, head, calibrated=c) for c in (False, True))
        if raw is None or cal is None:
            continue
        lines.append(f"| {name} | {HEAD_NAMES[head]} | {raw['n']} | {num(raw['reference'])} | {num(raw['self'])} "
                     f"| {num(raw['moved'])} / {num(cal['moved'])} | {num(raw['loss'], sign=True)} / {num(cal['loss'], sign=True)} "
                     f"| {num(raw['rho'], 2)} / {num(cal['rho'], 2)} | {num(cal['rho_min'], 2)}〜{num(cal['rho_max'], 2)} |")
    return lines


def r3_table(rs: list[dict]) -> list[str]:
    lines = ["| 形 | 対象の本数 | 移したhead（そのまま / 合わせ直し） | 台帳との差（合わせ直し） | 保つ割合ρ（そのまま / 合わせ直し） |",
             "|---|---|---|---|---|"]
    for form in FORMS:
        raw, cal = (summary(rs, "S4S", "ms", form=form, calibrated=c) for c in (False, True))
        if raw is None or cal is None:
            continue
        lines.append(f"| {FORM_NAMES[form]} | {raw['n']} | {num(raw['moved'])} / {num(cal['moved'])} "
                     f"| {num(-cal['below_reference'], sign=True)} | {num(raw['rho'], 2)} / {num(cal['rho'], 2)} |")
    return lines


def pool_table(rs: list[dict]) -> list[str]:
    """R4 and R5: MS (MLP only) for every setting, with its sources and rows."""
    lines = ["| 設定 | 移す元のシーン | 元ごとの行 | 対象の本数 | 移したhead（合わせ直し） | 台帳との差（合わせ直し） "
             "| ρ（そのまま / 合わせ直し） | 対象ごとのρの幅（合わせ直し） |", "|---|---|---|---|---|---|---|---|"]
    for setting in SETTINGS:
        raw, cal = (summary(rs, setting, "ms", calibrated=c) for c in (False, True))
        if raw is None or cal is None:
            continue
        first = next(r[setting] for r in rs if setting in r)
        scenes = "・".join(Path(s).parent.name[:6] for s in first["sources"])
        lines.append(f"| {SETTING_NAMES[setting]} | {scenes} | {first['rows_per_source']:,} | {cal['n']} "
                     f"| {num(cal['moved'])} | {num(-cal['below_reference'], sign=True)} "
                     f"| {num(raw['rho'], 2)} / {num(cal['rho'], 2)} | {num(cal['rho_min'], 2)}〜{num(cal['rho_max'], 2)} |")
    return lines


def readings_lines(rs: list[dict]) -> list[str]:
    done = "、".join(f"{s} {len(targets(rs, s))}/{NEED}" for s in SETTINGS)
    head = f"読み方（MS、MLPだけの形、合わせ直し。小さい損 = ρ ≥ 1/2）：揃った対象 {done}"
    out = readings(rs)
    if not out:
        return [head + "。すべての設定が揃ってから読む。"]
    yes = lambda b: "成り立つ" if b else "成り立たない"
    s4s = summary(rs, "S4S", "ms")
    lines = [head + "。", "",
             f"- ρ(S4S) = {num(out['rho']['S4S'], 2)}（対象ごとに{num(s4s['rho_min'], 2)}〜{num(s4s['rho_max'], 2)}）"
             + ("。境目の近く（0.4〜0.6）である。判定は変えない" if out["near"] else ""),
             f"- H73（学ぶシーンを増やすと、そろった空間で別のシーンへ移る）：{yes(out['H73'])}",
             f"- 曲線：Δ = ρ(N12) − ρ(N4の3通りの平均) = {num(out['delta'], 2, sign=True)}、4シーンの幅 {num(out['spread4'], 2)}、"
             f"ρ(S4S) + Δ = {num(out['rho']['S4S'] + out['delta'], 2)}"]
    if out["H73"]:
        nxt = ("段階C（共通の特徴空間の上で、DL3DVのSBFのrunで学ぶ、送らない共有のmaskの確率モデル。"
               "SBFの台帳と実バイトで比べる）を事前登録する")
    elif out["more_scenes"]:
        nxt = "シーンの数がまだ効く。3倍のプール（DL3DVの36シーン）を、同じ手順で事前登録する"
    else:
        nxt = ("共有のセット＋FiLMでそろえた空間でも、maskのheadは、DL3DVの12シーンからは別のシーンへ移らない（記録する）。"
               "この表現での段階Cの線は、この形で閉じる。テーマの主な線はFCGS（E069）")
    lines.append(f"- その後：{nxt}")
    return lines


def block(rs: list[dict], rs70: list[dict] | None = None) -> str:
    rs70 = e070.reports() if rs70 is None else rs70
    lines = ["### 集計（`python -m gsclab.analysis.transfer_pool` が自動生成。数はファイル全体に対する%）", ""]
    if not rs:
        return "\n".join(lines + ["probeの報告がまだない。", ""]) + "\n"
    lines += ["移す元のrun（SBF、λ0.002、codecのseed 0）：", ""] + sources_table(rs)
    lines += ["", "R2：S4Sの移す損と、SELFの減りのうち移したheadが保つ割合ρ（SELFと台帳はE070の報告から）：", ""]
    lines += r2_table(rs, rs70)
    lines += ["", "R3（記述）：S4SのMSの形：", ""] + r3_table(rs)
    lines += ["", "R4・R5：設定ごとのMS（MLPだけ）。曲線（N）は、行の合計16万：", ""] + pool_table(rs)
    lines += [""] + readings_lines(rs) + [""]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    replace_block(NOTE, block(reports()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
