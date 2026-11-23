"""How runs use a dictionary, from the dict_usage.json files of gsclab.probes.dict_usage (descriptive parts of the
dictionary theme's notes: E041's shared prior and E047's geometric block).

- cell(run): effective entries / the top entry's share / the dictionary term's RMS over the context's;
- overlap(runs): for runs that share one dictionary (the scenes of a pretraining), whether they read the same
  entries: the effective entries of their pooled mean attention (each run weighted equally) against the mean of
  their own, the Bhattacharyya coefficient sum_i sqrt(p_i q_i) of every pair of mean attentions (1: the same use,
  0: disjoint entries), and how many entries each number of runs uses (an entry is used by a run when its mean
  weight exceeds a quarter of the uniform weight).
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


def overlap(runs) -> dict | None:
    """None unless every run has its per-entry weights (dict_usage.json with mean_weight)."""
    usages = [read(r) for r in runs]
    if len(usages) < 2 or any(u is None or "mean_weight" not in u for u in usages):
        return None
    weights = [np.asarray(u["mean_weight"], dtype=np.float64) for u in usages]
    entries = len(weights[0])
    pairs = [float(np.sqrt(a * b).sum()) for a, b in itertools.combinations(weights, 2)]
    used = np.stack([w > 1.0 / (4 * entries) for w in weights]).sum(0)
    return {"entries": entries, "runs": len(weights), "pooled_effective": effective(np.mean(weights, 0)),
            "mean_effective": float(np.mean([effective(w) for w in weights])),
            "pairs_mean": float(np.mean(pairs)), "pairs_min": min(pairs), "pairs_max": max(pairs),
            "used_by": {k: int((used == k).sum()) for k in range(len(weights) + 1)}}


def overlap_line(runs) -> str | None:
    o = overlap(runs)
    if o is None:
        return None
    by = "・".join(f"{k}シーン {o['used_by'][k]}" for k in range(o["runs"], -1, -1))
    return (f"- シーンをまたいだ辞書の使われ方（記述）：{o['runs']}シーンを合わせた実質の項目は{o['pooled_effective']:.1f}"
            f"（各シーンの平均{o['mean_effective']:.1f}、{o['entries']}項目のうち）。シーンの組ごとの注意の重なり"
            f"（Bhattacharyya係数、1で同じ使い方）は平均{o['pairs_mean']:.2f}（{o['pairs_min']:.2f}〜{o['pairs_max']:.2f}）。"
            f"項目を使うシーンの数ごとの項目数（一様の重みの1/4を超える項目）：{by}。")
