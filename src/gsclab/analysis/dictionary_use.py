"""How runs use a dictionary, from the dict_usage.json files of gsclab.probes.dict_usage (descriptive parts of the
dictionary theme's notes: E041's shared prior and E047's geometric block).

- cell(run): effective entries / the top entry's share / the dictionary term's RMS over the context's;
- overlap(runs): for runs that share one dictionary (the scenes of a pretraining), whether they read the same
  entries: the effective entries of their pooled mean attention (each run weighted equally) against the mean of
  their own, the Bhattacharyya coefficient sum_i sqrt(p_i q_i) of every pair of mean attentions (1: the same use,
  0: disjoint entries), and how many entries each number of runs uses (an entry is used by a run when its mean
  weight exceeds a quarter of the uniform weight);
- against(run, pool): for a run outside that pretraining (a development scene that reads the frozen dictionary),
  whether it reads the entries the pretraining's scenes share: the Bhattacharyya coefficient of its mean attention
  with the pool's pooled mean attention, and its weight on the entries at least half of the pool's runs use.
"""
import itertools
import json
from pathlib import Path

import numpy as np


def read(run: Path) -> dict | None:
    path = Path(run) / "dict_usage.json"
    return json.loads(path.read_text()) if path.exists() else None


def cell(run: Path) -> str:
    u = read(run)
    if u is None:
        return "—"
    return f"{u['effective_entries']:.1f} / {u['top_share']['1']:.2f} / {u['contribution_rms_ratio']:.2f}"


def effective(p: np.ndarray) -> float:
    return float(np.exp(-(p * np.log(np.clip(p, 1e-12, None))).sum()))


def weights(runs) -> list | None:
    """The runs' mean attention per entry, or None unless every run has it (dict_usage.json with mean_weight)."""
    usages = [read(r) for r in runs]
    if any(u is None or "mean_weight" not in u for u in usages):
        return None
    return [np.asarray(u["mean_weight"], dtype=np.float64) for u in usages]


def used(w: np.ndarray) -> np.ndarray:
    """The entries a run uses: mean weight above a quarter of the uniform weight."""
    return w > 1.0 / (4 * len(w))


def overlap(runs) -> dict | None:
    """None unless every run has its per-entry weights (dict_usage.json with mean_weight)."""
    weights_ = weights(runs)
    if weights_ is None or len(weights_) < 2:
        return None
    entries = len(weights_[0])
    pairs = [float(np.sqrt(a * b).sum()) for a, b in itertools.combinations(weights_, 2)]
    used_ = np.stack([used(w) for w in weights_]).sum(0)
    return {"entries": entries, "runs": len(weights_), "pooled_effective": effective(np.mean(weights_, 0)),
            "mean_effective": float(np.mean([effective(w) for w in weights_])),
            "pairs_mean": float(np.mean(pairs)), "pairs_min": min(pairs), "pairs_max": max(pairs),
            "used_by": {k: int((used_ == k).sum()) for k in range(len(weights_) + 1)}}


def against(run, pool) -> dict | None:
    """The run's Bhattacharyya coefficient with the pool's pooled mean attention ("pooled") and its weight on the
    entries used by at least half of the pool's runs ("common"), or None while a dict_usage.json lacks mean_weight."""
    found = weights([run, *pool])
    if found is None or len(found) < 2:
        return None
    w, pool_w = found[0], found[1:]
    common = np.stack([used(p) for p in pool_w]).sum(0) >= len(pool_w) / 2
    return {"pooled": float(np.sqrt(w * np.mean(pool_w, 0)).sum()), "common": float(w[common].sum()),
            "common_entries": int(common.sum())}


def against_cell(run, pool) -> str:
    a = against(run, pool)
    return "—" if a is None else f"{a['pooled']:.2f} / {a['common']:.2f}"


def overlap_line(runs) -> str | None:
    o = overlap(runs)
    if o is None:
        return None
    runs = list(runs)
    by = "・".join(f"{k}シーン {o['used_by'][k]}" for k in range(o["runs"], -1, -1))
    rest = [against(r, runs[:i] + runs[i + 1:]) for i, r in enumerate(runs)]
    span = lambda key: f"{min(a[key] for a in rest):.2f}〜{max(a[key] for a in rest):.2f}"  # noqa: E731
    return (f"- シーンをまたいだ辞書の使われ方（記述）：{o['runs']}シーンを合わせた実質の項目は{o['pooled_effective']:.1f}"
            f"（各シーンの平均{o['mean_effective']:.1f}、{o['entries']}項目のうち）。シーンの組ごとの注意の重なり"
            f"（Bhattacharyya係数、1で同じ使い方）は平均{o['pairs_mean']:.2f}（{o['pairs_min']:.2f}〜{o['pairs_max']:.2f}）。"
            f"項目を使うシーンの数ごとの項目数（一様の重みの1/4を超える項目）：{by}。"
            f"各シーンを残りの{o['runs'] - 1}シーンと比べると（開発用のrunの列と同じ量）、重なり{span('pooled')}、"
            f"共通の項目（残りの半分以上が使う項目）への重み{span('common')}。")
