"""E079 (docs/experiments/E079_fcgs_objective_from_weights.md): the weights of FCGS's fidelity terms that best cancel the
rate's gradient at the released weights (stationarity), from gsclab.probes.fcgs_objective's Gram matrices, with the
note's reading (fixed before the probe).

For a set of scenes with weights w (1 each, or bootstrap counts), the mean gradients' inner products are
G_kl = sum_st w_s w_t M[(s, k), (t, l)] / (sum w)^2, M the Gram matrix of the per-scene term vectors. A form F (a
set of fidelity terms) is fitted by least squares: G_FF c = -G_FR; explained fraction EF = 1 - |g_R + sum c g|^2 /
|g_R|^2. Cross-fitted EF: c from the even-numbered scenes, EF on the odd ones' means, and the other way round,
averaged.

    python -m gsclab.analysis.fcgs_objective
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block

NOTE = NOTES / "E079_fcgs_objective_from_weights.md"
DATA = OUTPUTS / "E079" / "objective.json"
TERMS = ("mse", "ssim", "l1", "rate")
FORMS = {"F1": ("mse",), "F2": ("mse", "ssim"), "F3": ("l1", "ssim"), "F4": ("mse", "ssim", "l1")}
LABEL = {"mse": "MSE", "ssim": "1 − SSIM", "l1": "L1"}
MIN_EF, MAX_RATIO, NEAR = 0.5, 2.0, 0.05
BOOT = 1000


def mean_gram(m: np.ndarray, w: np.ndarray) -> np.ndarray:
    """4 x 4 inner products of the weighted mean gradients (terms in TERMS order)."""
    k = len(TERMS)
    s = len(w)
    m4 = m.reshape(s, k, s, k)
    return np.einsum("s,t,sktl->kl", w, w, m4) / w.sum() ** 2


def fit(g: np.ndarray, form: tuple) -> tuple[np.ndarray, float]:
    """(coefficients, in-sample EF) of form `form` on the inner products g."""
    idx = [TERMS.index(t) for t in form]
    r = TERMS.index("rate")
    a = g[np.ix_(idx, idx)]
    b = g[idx, r]
    c = np.linalg.solve(a, -b)
    return c, explained(g, form, c)


def explained(g: np.ndarray, form: tuple, c: np.ndarray) -> float:
    idx = [TERMS.index(t) for t in form]
    r = TERMS.index("rate")
    res = g[r, r] + 2 * c @ g[idx, r] + c @ g[np.ix_(idx, idx)] @ c
    return 1.0 - res / g[r, r]


def cross(m: np.ndarray, form: tuple) -> float:
    s = m.shape[0] // len(TERMS)
    even = np.array([1.0 if i % 2 == 0 else 0.0 for i in range(s)])
    odd = 1.0 - even
    out = []
    for a, b in ((even, odd), (odd, even)):
        c, _ = fit(mean_gram(m, a), form)
        out.append(explained(mean_gram(m, b), form, c))
    return float(np.mean(out))


def bootstrap(m: np.ndarray, form: tuple, seed: int = 79) -> np.ndarray:
    """[BOOT, len(form)] coefficients over scene resamples."""
    s = m.shape[0] // len(TERMS)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(BOOT):
        w = np.bincount(rng.integers(0, s, s), minlength=s).astype(float)
        out.append(fit(mean_gram(m, w), form)[0])
    return np.array(out)


def choose(cross_ef: dict) -> str:
    """The form with the highest cross-fitted EF, or one with fewer terms within NEAR of it (F1 < F2 = F3 < F4)."""
    best = max(cross_ef.values())
    size = {"F1": 1, "F2": 2, "F3": 2, "F4": 3}
    near = [f for f in cross_ef if cross_ef[f] >= best - NEAR]
    smallest = min(size[f] for f in near)
    return max((f for f in near if size[f] == smallest), key=lambda f: cross_ef[f])


def analyse(record: dict) -> dict:
    out = {}
    for lam, grams in record["grams"].items():
        m = np.array(grams["all"])
        s = m.shape[0] // len(TERMS)
        g = mean_gram(m, np.ones(s))
        forms = {}
        for name, form in FORMS.items():
            c, ef = fit(g, form)
            boot = bootstrap(m, form)
            forms[name] = {"coefficients": dict(zip(form, c.tolist())), "ef": ef, "cross_ef": cross(m, form),
                           "interval": {t: np.percentile(boot[:, i], [2.5, 97.5]).tolist() for i, t in enumerate(form)}}
        chosen = choose({f: v["cross_ef"] for f, v in forms.items()})
        r = TERMS.index("rate")
        norms = {t: math.sqrt(g[i, i]) for i, t in enumerate(TERMS)}
        cosines = {t: -g[i, r] / (norms[t] * norms["rate"]) for i, t in enumerate(TERMS[:3])}
        form = FORMS[chosen]
        c = np.array([forms[chosen]["coefficients"][t] for t in form])
        per_scene = []
        for i in range(s):
            w = np.zeros(s)
            w[i] = 1.0
            per_scene.append(explained(mean_gram(m, w), form, c))
        modules = {}
        for group in ("encoder", "decoder", "heads"):
            gm = mean_gram(np.array(grams[group]), np.ones(s))
            modules[group] = explained(gm, form, c)
        out[lam] = {"forms": forms, "chosen": chosen, "norms": norms, "cosines": cosines,
                    "per_scene_ef": [float(np.percentile(per_scene, q)) for q in (25, 50, 75)], "modules": modules}
    return out


def reading(res: dict) -> dict:
    chosen = {lam: r["chosen"] for lam, r in res.items()}
    form = next(iter(chosen.values()))
    same = len(set(chosen.values())) == 1
    ok = same and all(res[lam]["forms"][form]["cross_ef"] >= MIN_EF for lam in res)
    weights = {}
    if ok:
        for t in FORMS[form]:
            values = [res[lam]["forms"][form]["coefficients"][t] for lam in res]
            signs = {np.sign(v) for v in values}
            if len(signs) != 1 or 0 in signs or max(abs(v) for v in values) / min(abs(v) for v in values) > MAX_RATIO:
                ok = False
                break
            weights[t] = float(np.sign(values[0]) * math.exp(np.mean([math.log(abs(v)) for v in values])))
    return {"estimated": ok, "form": form if ok else None, "weights": weights if ok else {"mse": 1.0},
            "chosen": chosen}


def num(v: float, digits: int = 3) -> str:
    return f"{v:.{digits}g}".replace("-", "−")


def block(record: dict) -> str:
    res = analyse(record)
    read = reading(res)
    lines = ["### 集計（`python -m gsclab.analysis.fcgs_objective` が自動生成）", "",
             f"64シーン × 視点{record['views']}枚、部分ごとに{record['rows']:,}行。θは変換のパラメータ"
             f"（{sum(record['parameters'].values()):,}個：" + "、".join(f"{k} {v:,}" for k, v in record["parameters"].items())
             + "）。", "",
             "| λ | 形 | 係数（95%区間） | EF | 交差のEF |", "|---|---|---|---|---|"]
    for lam, r in res.items():
        for name, f in r["forms"].items():
            coef = "、".join(f"{LABEL[t]} {num(c)}（{num(f['interval'][t][0])}〜{num(f['interval'][t][1])}）"
                            for t, c in f["coefficients"].items())
            mark = " ← 選んだ形" if name == r["chosen"] else ""
            lines.append(f"| {lam} | {name}{mark} | {coef} | {f['ef']:.3f} | {f['cross_ef']:.3f} |")
    lines += ["", "| λ | ‖g_R‖ | ‖g_M‖ | ‖g_S‖ | ‖g_L‖ | cos(−g_R, g_M) | cos(−g_R, g_S) | cos(−g_R, g_L) | "
              "シーンごとのEF（25・50・75%） | 部品ごとのEF（符号器・復号器・head） |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for lam, r in res.items():
        n, c = r["norms"], r["cosines"]
        lines.append(f"| {lam} | {num(n['rate'])} | {num(n['mse'])} | {num(n['ssim'])} | {num(n['l1'])} | "
                     f"{c['mse']:.3f} | {c['ssim']:.3f} | {c['l1']:.3f} | "
                     + "・".join(f"{v:.2f}" for v in r["per_scene_ef"]) + " | "
                     + "・".join(f"{r['modules'][g]:.2f}" for g in ("encoder", "decoder", "heads")) + " |")
    verdict = (f"推定できた：形{read['form']}、H-Eの忠実度 = " + " ＋ ".join(f"{num(w)} × {LABEL[t]}"
                                                                for t, w in read["weights"].items())
               if read["estimated"] else "推定できない：H-Eの忠実度はMSEだけとする")
    lines += ["", f"読み方（事前に固定）：λごとに選んだ形 {read['chosen']} → **{verdict}**。", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args(argv)
    replace_block(NOTE, block(json.loads(args.data.read_text())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
