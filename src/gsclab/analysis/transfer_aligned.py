"""E070 (docs/experiments/E070_aligned_transfer.md): the aligned-transfer probe's reports (gsclab.probes.transfer_aligned,
one JSON per target run in outputs/E070/probe/) as the note's results block, with the note's rules.
Families: U (O0: the official render MLPs, learnt per scene) and S (SBF: E035's shared set S128 + the scene's FiLM),
each with its Scaffold-GS stage learnt with seed 0 and seed 1; lambda 0.002, codec seed 0 (S1S: codec seed 1).
Kept share rho = (ledger's mask - transferred) / (ledger's mask - SELF) for the mask heads, (B0 - transferred) /
(B0 - SELF) for the others; each term the mean over a setting's targets (a ratio of means, as E055). In % of the file.
The rules (fixed before any E070 run existed), on MS with the calibration refitted on the target:
  G70  rho(S2S) >= 1/2: the shared set aligns the coordinates for the probability model;
  C70  rho(S2U) <  1/2: E055's reading (i) holds with the float codec too (the contrast's premise);
  H70  rho(S3S) >= 1/2: once aligned, the heads also move between scenes;
  S1S  (only after G70 fails) rho(S1S) >= 1/2: SBF's heads move between codec seeds.

    python -m gsclab.analysis.transfer_aligned
"""
import argparse
import json
import re
from pathlib import Path

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, link, read_results, replace_block, wandb_links

NOTE = NOTES / "E070_aligned_transfer.md"
REPORTS = OUTPUTS / "E070" / "probe"
SCENES = ("counter", "kitchen", "bonsai")
SETTINGS = ("S2U", "S2S", "S3U", "S3S", "S1S")
SETTING_NAMES = {"S2U": "S2U 公式の描画MLP、Scaffold-GSの段のseed違い", "S2S": "S2S 共有のセット＋FiLM、Scaffold-GSの段のseed違い",
                 "S3U": "S3U 公式の描画MLP、別のシーン", "S3S": "S3S 共有のセット＋FiLM、別のシーン",
                 "S1S": "S1S 共有のセット＋FiLM、codecのseed違い"}
NEED = {"S2U": 6, "S2S": 6, "S3U": 6, "S3S": 6, "S1S": 6}
HEADS = ("ms", "me", "gs", "ps", "fe")
HEAD_NAMES = {"ms": "MS mask", "me": "ME mask", "gs": "GS Gaussのスケール", "ps": "PS position scaling", "fe": "FE 特徴"}
FORMS = ("ms", "ms_residual", "ms_dict", "ms_dict_frozen")
FORM_NAMES = {"ms": "MLPだけ", "ms_residual": "MLPのブロック", "ms_dict": "DCAEの辞書のブロック",
              "ms_dict_frozen": "辞書のブロック（表は乱数のまま固定）"}
SMALL = 0.5
RUN = re.compile(r"(?P<exp>E\d+)/mipnerf360/(?P<scene>\w+)/(?P<kind>float|shared_film)_lmb0\.002(_s128f)?"
                 r"(?P<sg>_sg1)?_seed(?P<seed>\d)$")


def label(run: str) -> dict:
    m = RUN.match(run)
    return {"family": "U" if m["kind"] == "float" else "S", "scene": m["scene"], "stage_seed": int(bool(m["sg"])),
            "codec_seed": int(m["seed"])}


def reports(folder: Path = REPORTS) -> list[dict]:
    out = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
    out = [{**r, **label(r["run"])} for r in out]
    return sorted(out, key=lambda r: (r["family"], SCENES.index(r["scene"]), r["stage_seed"], r["codec_seed"]))


def reference(r: dict, head: str) -> float:
    return r["ledger_mask"] if head.startswith("m") else r["self"][head + "_b0"]


def targets(rs: list[dict], setting: str) -> list[dict]:
    return [r for r in rs if setting in r]


def kept(ref: float, own: float, moved: float) -> float:
    saving = ref - own
    return (ref - moved) / saving if saving > 0 else float("nan")


def summary(rs: list[dict], setting: str, head: str, form: str | None = None, calibrated: bool = True) -> dict | None:
    """Means over the setting's targets: reference, SELF, transferred bits; the loss and the kept share rho."""
    ts = targets(rs, setting)
    key = (form or head) + ("_calibrated" if calibrated else "")
    if not ts or any(key not in r[setting] for r in ts):
        return None
    mean = lambda f: sum(f(r) for r in ts) / len(ts)
    ref, own, moved = mean(lambda r: reference(r, head)), mean(lambda r: r["self"][head]), mean(lambda r: r[setting][key])
    per_target = [kept(reference(r, head), r["self"][head], r[setting][key]) for r in ts]
    return {"n": len(ts), "reference": ref, "self": own, "moved": moved, "loss": moved - own,
            "rho": kept(ref, own, moved), "below_reference": ref - moved,
            "rho_min": min(per_target), "rho_max": max(per_target)}


def readings(rs: list[dict]) -> dict:
    """The note's rules once S2U, S2S, S3U, S3S are complete (6 targets each); S1S when its 6 targets are."""
    main = ("S2U", "S2S", "S3U", "S3S")
    if any(len(targets(rs, s)) != NEED[s] for s in main):
        return {}
    rho = {s: summary(rs, s, "ms")["rho"] for s in main}
    out = {"rho": rho, "G70": rho["S2S"] >= SMALL, "C70": rho["S2U"] < SMALL, "H70": rho["S3S"] >= SMALL}
    if len(targets(rs, "S1S")) == NEED["S1S"]:
        rho["S1S"] = summary(rs, "S1S", "ms")["rho"]
        out["S1S"] = rho["S1S"] >= SMALL
    return out


def num(v: float, digits: int = 3, sign: bool = False) -> str:
    if v != v:
        return "—"
    return (f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}").replace("-", "−")


def runs_table(rs: list[dict]) -> list[str]:
    links = wandb_links()
    lines = ["| 系 | シーン | Scaffold-GSの段のseed | codecのseed | PSNR | B | 台帳のmask | W&B |", "|---|---|---|---|---|---|---|---|"]
    for r in rs:
        run = OUTPUTS / r["run"]
        values = read_results(run / "results.json") if (run / "results.json").exists() else {}
        size = f"{(run / 'scene.bin').stat().st_size:,}" if (run / "scene.bin").exists() else "—"
        url = links.get(str(run.relative_to(ROOT)), "") if run.is_relative_to(ROOT) else ""
        lines.append(f"| {r['family']} | {r['scene']} | {r['stage_seed']} | {r['codec_seed']} "
                     f"| {num(values.get('PSNR', float('nan')))} | {size} | {num(r['ledger_mask'])}% | {link(url)} |")
    return lines


def r1_table(rs: list[dict]) -> list[str]:
    lines = ["| 系 | シーン | 段のseed | codecのseed | 台帳のmask | MS | ME | MC | GS：B0 → SELF | PS：B0 → SELF | FE：B0 → SELF |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rs:
        s = r["self"]
        lines.append(f"| {r['family']} | {r['scene']} | {r['stage_seed']} | {r['codec_seed']} | {num(r['ledger_mask'])} "
                     f"| {num(s['ms'])} | {num(s['me'])} | {num(s['mc'])} | "
                     + " | ".join(f"{num(s[h + '_b0'])} → {num(s[h])}" for h in ("gs", "ps", "fe")) + " |")
    return lines


def r2_table(rs: list[dict]) -> list[str]:
    lines = ["| 設定 | head | 対象の本数 | 基準（台帳かB0） | SELF | 移したhead（そのまま / 合わせ直し） "
             "| 移す損（そのまま / 合わせ直し） | 保つ割合ρ（そのまま / 合わせ直し） | 対象ごとのρの幅（合わせ直し） |",
             "|---|---|---|---|---|---|---|---|---|"]
    for setting in SETTINGS:
        for head in HEADS:
            raw, cal = (summary(rs, setting, head, calibrated=c) for c in (False, True))
            if raw is None or cal is None:
                continue
            lines.append(f"| {SETTING_NAMES[setting]} | {HEAD_NAMES[head]} | {raw['n']} | {num(raw['reference'])} "
                         f"| {num(raw['self'])} | {num(raw['moved'])} / {num(cal['moved'])} "
                         f"| {num(raw['loss'], sign=True)} / {num(cal['loss'], sign=True)} "
                         f"| {num(raw['rho'], 2)} / {num(cal['rho'], 2)} | {num(cal['rho_min'], 2)}〜{num(cal['rho_max'], 2)} |")
    return lines


def r3_table(rs: list[dict]) -> list[str]:
    lines = ["| 設定 | 形 | 対象の本数 | 移したhead（そのまま / 合わせ直し） | 台帳との差（合わせ直し） | 保つ割合ρ（そのまま / 合わせ直し） |",
             "|---|---|---|---|---|---|"]
    for setting in ("S3U", "S3S"):
        for form in FORMS:
            raw, cal = (summary(rs, setting, "ms", form=form, calibrated=c) for c in (False, True))
            if raw is None or cal is None:
                continue
            lines.append(f"| {setting} | {FORM_NAMES[form]} | {raw['n']} | {num(raw['moved'])} / {num(cal['moved'])} "
                         f"| {num(-cal['below_reference'], sign=True)} | {num(raw['rho'], 2)} / {num(cal['rho'], 2)} |")
    return lines


def readings_lines(rs: list[dict]) -> list[str]:
    done = "、".join(f"{s} {len(targets(rs, s))}/{NEED[s]}" for s in SETTINGS)
    head = f"読み方（MS、合わせ直し。小さい損 = ρ ≥ 1/2）：揃った対象 {done}"
    out = readings(rs)
    if not out:
        return [head + "。S2U・S2S・S3U・S3Sが揃ってから読む。"]
    yes = lambda b: "成り立つ" if b else "成り立たない"
    lines = [head + "。", "", "- ρ：" + "、".join(f"{s} {num(v, 2)}" for s, v in out["rho"].items()),
             f"- G70（S2Sが小さい：共有のセットで座標がそろう）：{yes(out['G70'])}",
             f"- C70（S2Uが大きい：E055の(i)が、floatのcodecでも成り立つ）：{yes(out['C70'])}",
             f"- H70（S3Sが小さい：そろった空間で、別のシーンへも移る）：{yes(out['H70'])}"]
    if "S1S" in out:
        lines.append(f"- S1S（codecのseed違いで移る）：{yes(out['S1S'])}")
    if out["G70"] and out["C70"]:
        nxt = ("段階C（共通の特徴空間の上の、送らない共有の確率モデル）を事前登録する" if out["H70"] else
               "座標はそろうが、シーンの中身が違う。学ぶシーンを増やす形（共有のセットで学んだDL3DVのシーンから移す）を事前登録する")
    elif out["G70"]:
        nxt = "E055の(i)がfloatのcodecでは再現しないので、G70の差を共有のセットのせいとは言えない（記録する）"
    elif "S1S" not in out:
        nxt = "S1Sのrunを回してから読む"
    elif out["S1S"]:
        nxt = "共有のセット＋FiLMでは、確率モデルにとっての座標はそろわない（記録する。FiLMなしの形を記述で確かめる）"
    else:
        nxt = "SBFでは、codecのseedの違いでもheadが移らない。この形では座標を読めない（記録する）"
    lines.append(f"- その後：{nxt}")
    return lines


def block(rs: list[dict]) -> str:
    lines = ["### 集計（`python -m gsclab.analysis.transfer_aligned` が自動生成。数はファイル全体に対する%）", ""]
    if not rs:
        return "\n".join(lines + ["probeの報告がまだない。", ""]) + "\n"
    lines += ["対象のrun（λ0.002）：", ""] + runs_table(rs)
    lines += ["", "R1：対象のrunごとの、SELF（2分割）のビット。maskは台帳と、ほかはCOSAの確率モデルB0と比べる。", ""] + r1_table(rs)
    lines += ["", "R2：移す損と、SELFの減りのうち移したheadが保つ割合ρ：", ""] + r2_table(rs)
    if targets(rs, "S3U") or targets(rs, "S3S"):
        lines += ["", "R3（記述）：S3のMSの形：", ""] + r3_table(rs)
    lines += [""] + readings_lines(rs) + [""]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--needs-s1s", action="store_true",
                        help="writes nothing; exit 0 when the rules need S1S's runs (the four settings complete, G70 "
                             "does not hold), 1 otherwise (for the queue)")
    args = parser.parse_args(argv)
    if args.needs_s1s:
        out = readings(reports())
        return 0 if out and not out["G70"] else 1
    replace_block(NOTE, block(reports()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
