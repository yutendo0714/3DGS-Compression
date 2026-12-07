"""E055 (docs/experiments/E055_transfer_probe.md): the transfer probe's reports (gsclab.probes.transfer, one JSON per
target run in outputs/E055/probe/) as the note's results block. Descriptive; the readings are the note's:
  R1 what each head saves on its own run (SELF, 2-fold) against the ledger (mask) or COSA's prior B0 (the others);
  R2 every setting's transfer loss (transferred - SELF) and the share of the SELF saving a transferred head keeps;
  R3 S4's mask head forms (MLP, MLP block, DCAE dictionary block, the dictionary block with its table frozen at random);
  the reading rules and the follow-up branch, on the settings not seen before the note was written (S2, S4).
Kept share rho = (reference - transferred) / (reference - SELF), the reference being the ledger's mask (mask heads) or
B0 (the others), each summed over a setting's targets (a ratio of means). In % of the file throughout.
How the rules are read (fixed on 12-04 before S2 and S4 existed; the note's "読み方の細部"): on MS, with the
calibration refitted on the target (its 10 slot biases are sent, about 20 bytes, left out of the bits), over the
lambda-0.002 targets (S2 and S2r pooled: 6 targets; S1, S3, S4: the 6 lambda-0.002 targets); a loss is "small" when
rho >= 1/2. The branch: MS (the MLP form) or ME, calibrated, over S4's 6 lambda-0.002 targets.

    python -m gsclab.analysis.transfer_probe
"""
import argparse
import json
import re
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block

NOTE = NOTES / "E055_transfer_probe.md"
REPORTS = OUTPUTS / "E055" / "probe"
SCENES = ("counter", "kitchen", "bonsai")
LAMBDAS = ("0.0006", "0.002", "0.008")
MAIN_LAMBDA = "0.002"
SETTINGS = ("S1", "S2", "S2r", "S3", "S4")
SETTING_NAMES = {"S1": "S1 codecのseed違い", "S2": "S2 Scaffold-GSの段のseed違い（元のrunへ）",
                 "S2r": "S2 同（学び直したrunへ）", "S3": "S3 別のシーン（1つ抜き）", "S4": "S4 DL3DVの12シーン"}
HEADS = ("ms", "me", "gs", "ps", "fe")
HEAD_NAMES = {"ms": "MS mask", "me": "ME mask", "gs": "GS Gaussのスケール", "ps": "PS position scaling",
              "fe": "FE 特徴"}
FORMS = ("ms", "ms_residual", "ms_dict", "ms_dict_frozen")
FORM_NAMES = {"ms": "MLPだけ", "ms_residual": "MLPのブロック", "ms_dict": "DCAEの辞書のブロック",
              "ms_dict_frozen": "辞書のブロック（表は乱数のまま固定）"}
SMALL = 0.5                      # a loss is small when the transferred head keeps at least this share of SELF's saving
BRANCH_SAVING = 0.2              # the branch: the transferred mask head below the ledger by this much (% of the file)
RUN = re.compile(r"(?P<exp>E\d+)/mipnerf360/(?P<scene>\w+)/orbit_lmb(?P<lam>[\d.]+)_rotsteps(?P<sg>_sg1)?_seed(?P<seed>\d)")


def label(report: dict) -> dict:
    m = RUN.match(report["run"])
    return {"scene": m["scene"], "lam": m["lam"], "seed": int(m["seed"]), "reseeded": bool(m["sg"])}


def reports(folder: Path = REPORTS) -> list[dict]:
    out = []
    for path in sorted(folder.glob("*.json")):
        r = json.loads(path.read_text())
        out.append({**r, **label(r)})
    order = {s: i for i, s in enumerate(SCENES)}
    return sorted(out, key=lambda r: (r["reseeded"], order[r["scene"]], LAMBDAS.index(r["lam"]), r["seed"]))


def reference(r: dict, head: str) -> float:
    return r["ledger_mask"] if head.startswith("m") else r["self"][head + "_b0"]


def targets(rs: list[dict], setting: str, lam: str | None = MAIN_LAMBDA) -> list[dict]:
    return [r for r in rs if setting in r and (lam is None or r["lam"] == lam)]


def summary(rs: list[dict], setting: str, head: str, form: str | None = None, lam: str | None = MAIN_LAMBDA,
            calibrated: bool = True) -> dict | None:
    """Means over the setting's targets: reference, SELF, transferred bits; the loss and the kept share rho."""
    ts = targets(rs, setting, lam)
    key = (form or head) + ("_calibrated" if calibrated else "")
    if not ts or any(key not in r[setting] for r in ts):
        return None
    ref = sum(reference(r, head) for r in ts) / len(ts)
    own = sum(r["self"][head] for r in ts) / len(ts)
    moved = sum(r[setting][key] for r in ts) / len(ts)
    saving = ref - own
    return {"n": len(ts), "reference": ref, "self": own, "moved": moved, "loss": moved - own,
            "rho": (ref - moved) / saving if saving > 0 else float("nan"), "below_reference": ref - moved}


def pooled_s2(rs: list[dict], head: str = "ms", calibrated: bool = True) -> dict | None:
    """S2 in both directions as one setting (6 targets)."""
    parts = [summary(rs, s, head, calibrated=calibrated) for s in ("S2", "S2r")]
    if any(p is None for p in parts):
        return None
    n = sum(p["n"] for p in parts)
    mean = {k: sum(p[k] * p["n"] for p in parts) / n for k in ("reference", "self", "moved")}
    saving = mean["reference"] - mean["self"]
    return {"n": n, **mean, "loss": mean["moved"] - mean["self"], "below_reference": mean["reference"] - mean["moved"],
            "rho": (mean["reference"] - mean["moved"]) / saving if saving > 0 else float("nan")}


def complete(rs: list[dict], setting: str) -> bool:
    need = 3 if setting in ("S2", "S2r") else 2 * len(SCENES)
    return len(targets(rs, setting)) == need


def readings(rs: list[dict]) -> dict:
    """The note's rules (on MS, calibrated, lambda 0.002) and its branch, once S2 (both ways) and S4 are complete."""
    if not all(complete(rs, s) for s in SETTINGS):
        return {}
    rho = {"S1": summary(rs, "S1", "ms")["rho"], "S2": pooled_s2(rs)["rho"], "S3": summary(rs, "S3", "ms")["rho"],
           "S4": summary(rs, "S4", "ms")["rho"]}
    small = {s: v >= SMALL for s, v in rho.items()}
    branch = {h: summary(rs, "S4", h) for h in ("ms", "me")}
    return {
        "rho": rho,
        "content": small["S2"] and not small["S3"] and not small["S4"],         # (ii)
        "gauge": not small["S2"],                                                # (i)
        "scenes": small["S4"] and not small["S3"],
        "branch": {h: b["below_reference"] >= BRANCH_SAVING and b["rho"] >= SMALL for h, b in branch.items()},
        "branch_numbers": branch,
    }


def num(v: float, digits: int = 3, sign: bool = False) -> str:
    if v != v:
        return "—"
    return (f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}").replace("-", "−")


def r1_table(rs: list[dict]) -> list[str]:
    lines = ["| run | λ | seed | 台帳のmask | MS | ME | MC | GS：B0 → SELF | PS：B0 → SELF | FE：B0 → SELF |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rs:
        s = r["self"]
        name = r["scene"] + ("（Scaffold-GSを学び直し）" if r["reseeded"] else "")
        lines.append(f"| {name} | {r['lam']} | {r['seed']} | {num(r['ledger_mask'])} | {num(s['ms'])} | {num(s['me'])} "
                     f"| {num(s['mc'])} | " + " | ".join(f"{num(s[h + '_b0'])} → {num(s[h])}" for h in ("gs", "ps", "fe"))
                     + " |")
    return lines


def r1_means(rs: list[dict]) -> list[str]:
    lines = ["| λ | 本数 | mask：台帳 − MS / ME / MC | GS：B0 − SELF | PS：B0 − SELF | FE：B0 − SELF |",
             "|---|---|---|---|---|---|"]
    for lam in LAMBDAS:
        ts = [r for r in rs if r["lam"] == lam and not r["reseeded"]]
        if not ts:
            continue
        mean = lambda f: sum(f(r) for r in ts) / len(ts)
        mask = " / ".join(num(mean(lambda r, h=h: r["ledger_mask"] - r["self"][h])) for h in ("ms", "me", "mc"))
        rest = " | ".join(num(mean(lambda r, h=h: r["self"][h + "_b0"] - r["self"][h])) for h in ("gs", "ps", "fe"))
        lines.append(f"| {lam} | {len(ts)} | {mask} | {rest} |")
    return lines


def r2_table(rs: list[dict], lam: str | None) -> list[str]:
    lines = ["| 設定 | head | 対象の本数 | 基準（台帳かB0） | SELF | 移したhead（そのまま / 合わせ直し） "
             "| 移す損（そのまま / 合わせ直し） | 保つ割合ρ（そのまま / 合わせ直し） |",
             "|---|---|---|---|---|---|---|---|"]
    for setting in SETTINGS:
        for head in HEADS:
            raw, cal = (summary(rs, setting, head, lam=lam, calibrated=c) for c in (False, True))
            if raw is None:
                continue
            lines.append(f"| {SETTING_NAMES[setting]} | {HEAD_NAMES[head]} | {raw['n']} | {num(raw['reference'])} "
                         f"| {num(raw['self'])} | {num(raw['moved'])} / {num(cal['moved'])} "
                         f"| {num(raw['loss'], sign=True)} / {num(cal['loss'], sign=True)} "
                         f"| {num(raw['rho'], 2)} / {num(cal['rho'], 2)} |")
    return lines


def r3_table(rs: list[dict]) -> list[str]:
    lines = ["| 形 | λ | 対象の本数 | 移したhead（そのまま / 合わせ直し） | 台帳との差（合わせ直し） | 保つ割合ρ（そのまま / 合わせ直し） |",
             "|---|---|---|---|---|---|"]
    for lam in (MAIN_LAMBDA, None):
        for form in FORMS:
            raw, cal = (summary(rs, "S4", "ms", form=form, lam=lam, calibrated=c) for c in (False, True))
            if raw is None:
                continue
            lines.append(f"| {FORM_NAMES[form]} | {lam or 'すべて'} | {raw['n']} | {num(raw['moved'])} / {num(cal['moved'])} "
                         f"| {num(-cal['below_reference'], sign=True)} | {num(raw['rho'], 2)} / {num(cal['rho'], 2)} |")
    return lines


def readings_lines(rs: list[dict]) -> list[str]:
    done = {s: len(targets(rs, s)) for s in SETTINGS}
    head = "読み方（MS、合わせ直し、λ0.002の対象。小さい損 = ρ ≥ 1/2）：揃った対象の数 " + "、".join(
        f"{s} {n}" for s, n in done.items())
    out = readings(rs)
    if not out:
        return [head + "。S2（両向き）とS4が揃ってから読む。"]
    yes = lambda b: "成り立つ" if b else "成り立たない"
    rho = out["rho"]
    lines = [head + "。", "",
             "- ρ：" + "、".join(f"{s} {num(v, 2)}" for s, v in rho.items()) + "（S2は両向きの6本）",
             f"- (ii) 中身の違い（S2が小さく、S3・S4が大きい）：{yes(out['content'])}",
             f"- (i) 座標の不定性（S2が大きい）：{yes(out['gauge'])}",
             f"- 学ぶシーンの数が効く（S4が小さく、S3が大きい）：{yes(out['scenes'])}"]
    for h, ok in out["branch"].items():
        b = out["branch_numbers"][h]
        lines.append(f"- その後の分岐（S4の{h.upper()}が、台帳よりファイルの{BRANCH_SAVING}%以上少なく、ρ ≥ 1/2）："
                     f"{yes(ok)}（台帳との差 {num(-b['below_reference'], sign=True)}%、ρ {num(b['rho'], 2)}）")
    return lines


# ---------------------------------------------------------------- GS, PS, FE again with heads started at B0 (12-06)

ZERO_BIAS = OUTPUTS / "E055" / "probe_zero_bias"
STARTS = ("b0", "e034")
STREAMS = ("gs", "ps", "fe")


def zero_bias_reports(folder: Path = ZERO_BIAS) -> dict[str, dict]:
    """gsclab.probes.transfer --zero-bias's reports by run."""
    out = {}
    for path in sorted(folder.glob("*.json")):
        r = json.loads(path.read_text())
        out[r["run"]] = r
    return out


def zero_bias_summary(rs: list[dict], zb: dict, setting: str, head: str, lam: str | None) -> dict | None:
    """Means over the targets with both reports: B0, and per start SELF, transferred (as is / calibrated), rho
    (calibrated) and the share of kept heads that are the start itself (step 0)."""
    ts = [r for r in rs if (lam is None or r["lam"] == lam) and r["run"] in zb and "self" in zb[r["run"]]
          and (setting == "self" or setting in zb[r["run"]])]
    if not ts:
        return None
    mean = lambda f: sum(f(r) for r in ts) / len(ts)
    reference = mean(lambda r: r["self"][head + "_b0"])
    out = {"n": len(ts), "reference": reference}
    for start in STARTS:
        own = mean(lambda r: zb[r["run"]]["self"][start][head])
        part = {"self": own}
        if setting == "self":
            steps = [s for r in ts for s in zb[r["run"]]["self"][start + "_steps"][head]]
        else:
            part["moved"] = mean(lambda r: zb[r["run"]][setting][start][head])
            part["calibrated"] = mean(lambda r: zb[r["run"]][setting][start][head + "_calibrated"])
            saving = reference - own
            part["rho"] = (reference - part["calibrated"]) / saving if saving > 0 else float("nan")
            steps = [s for r in ts for s in zb[r["run"]][setting][start + "_steps"][head]]
        part["start_kept"] = sum(s == 0 for s in steps) / len(steps)
        out[start] = part
    return out


def zero_bias_check(rs: list[dict], zb: dict) -> float | None:
    """The largest |E034's start computed again - the first computation| over every number both have (% of the file)."""
    diffs = []
    for r in rs:
        again = zb.get(r["run"])
        if not again or "self" not in again:
            continue
        diffs += [abs(again["self"]["e034"][h] - r["self"][h]) for h in STREAMS]
        for setting in SETTINGS:
            if setting in again and setting in r:
                diffs += [abs(again[setting]["e034"][k] - r[setting][k])
                          for h in STREAMS for k in (h, h + "_calibrated")]
    return max(diffs) if diffs else None


def zero_bias_lines(rs: list[dict], zb: dict) -> list[str]:
    if not zb:
        return []
    lines = ["GS・PS・FEを、B0から始めるhead（出力のbiasも0）で計算し直したもの（記述。12-06に見つけた初期化の不具合の確認）。"
             "「E034の始め」は、最初の計算と同じ始め（B0 ＋ 出力のbias）でもう一度当てはめたもの。"
             "「始めが残った」は、早期終了で始めの状態（step 0）が残ったheadの割合。", "",
             "| 設定 | head | λ | 本数 | B0 | SELF（B0から / E034の始め） | 移したhead そのまま（同） | 合わせ直し（同） "
             "| ρ 合わせ直し（同） | 始めが残った（同） |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for setting in ("self",) + SETTINGS:
        for lam in (MAIN_LAMBDA, None):
            if setting in ("S2", "S2r") and lam is None:
                continue
            for head in STREAMS:
                s = zero_bias_summary(rs, zb, setting, head, lam)
                if s is None:
                    continue
                b, e = s["b0"], s["e034"]                  # the two starts
                own = f"{num(b['self'])} / {num(e['self'])}"
                if setting == "self":
                    moved = cal = rho = "—"
                else:
                    moved = f"{num(b['moved'])} / {num(e['moved'])}"
                    cal = f"{num(b['calibrated'])} / {num(e['calibrated'])}"
                    rho = f"{num(b['rho'], 2)} / {num(e['rho'], 2)}"
                kept = f"{b['start_kept']:.0%} / {e['start_kept']:.0%}"
                name = "SELF（2分割）" if setting == "self" else SETTING_NAMES[setting]
                lines.append(f"| {name} | {HEAD_NAMES[head]} | {lam or 'すべて'} | {s['n']} | {num(s['reference'])} "
                             f"| {own} | {moved} | {cal} | {rho} | {kept} |")
    check = zero_bias_check(rs, zb)
    if check is not None:
        lines += ["", f"確かめ：E034の始めでもう一度当てはめた値と、最初の計算の値の差は、最大でファイルの{num(check, 4)}%。"]
    return lines


def block(rs: list[dict], zb: dict | None = None) -> str:
    lines = ["### 集計（`python -m gsclab.analysis.transfer_probe` が自動生成。記述。数はファイル全体に対する%）", "",
             "R1：対象のrunごとの、SELF（2分割）のビット。maskは台帳と、ほかはCOSAの確率モデルB0と比べる。", ""]
    lines += r1_table(rs) + ["", "R1の平均（開発用のrun。減り＝基準 − SELF）：", ""] + r1_means(rs)
    lines += ["", "R2：移す損と、SELFの減りのうち移したheadが保つ割合ρ。λ0.002の対象（S2の対象はλ0.002だけ）：", ""]
    lines += r2_table(rs, MAIN_LAMBDA)
    lines += ["", "R2（記述）：すべてのλの対象：", ""] + r2_table(rs, None)
    if targets(rs, "S4", None):
        lines += ["", "R3：S4のMSの形：", ""] + r3_table(rs)
    if zb:
        lines += [""] + zero_bias_lines(rs, zb)
    lines += [""] + readings_lines(rs) + [""]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    replace_block(NOTE, block(reports(), zero_bias_reports()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
