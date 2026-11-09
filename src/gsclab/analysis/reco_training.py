"""E016 tables (ReCo-T): official float (O0, E012, 3 seeds) vs region codes in the context (R1, 2 seeds).

Seed-mean three-point curves on playroom, their BD-rates (PSNR, SSIM, LPIPS) with the seed
bootstrap of E012, the pre-registered rule H16 of docs/experiments/E016_reco_training.md, and
descriptive stream shares and code usage per run (helpers shared with gsclab.analysis.set_training).

    python -m gsclab.analysis.reco_training
"""
import json

import numpy as np
import yaml

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, replace_block
from .orbit_replicates import run_dir as e012_dir
from .orbit_training import LAMBDAS, SCENE, point
from . import set_training as e014

NOTE = NOTES / "E016_reco_training.md"
ARMS = {"O0": None, "R1": "_regions"}
SEEDS = {"O0": (0, 1, 2), "R1": (0, 1)}
STREAMS = ("anchor_latent", "feat", "offset", "gaussian_scaling", "reco_codes")


def run_dir(arm: str, lam: str, seed: int):
    if arm == "O0":
        return e012_dir("O0", lam, seed)
    return OUTPUTS / "E016" / SCENE[0] / SCENE[1] / f"reco_lmb{lam}{ARMS[arm]}_seed{seed}"


def cells() -> dict:
    return {(arm, lam): [point(run_dir(arm, lam, s)) for s in SEEDS[arm]] for arm in ARMS for lam in LAMBDAS}


def code_usage(run) -> dict | None:
    """Per level, over the blocks that are sent (occupied by the final anchors): their number, the share
    of non-zero code symbols, the learned prior std (symbols) and the level's bytes in scene.bin."""
    path = run["dir"] / "checkpoints" / "final.pt"
    if not path.exists():
        return None
    import torch
    from ..paths import ensure_cosa_importable

    ensure_cosa_importable()
    from scaffold_codec.entropy import gaussian_scale_index_for_scale, indexed_gaussian_scale
    from ..models.cosa_reco import RECO_INDEX_GAIN, RECO_SCALE_INIT

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["model_state"]
    model_cfg = yaml.safe_load((run["dir"] / "config.yaml").read_text())["model"]
    grid, scale = float(model_cfg["anchor_grid_size"]), float(model_cfg["anchor_latent_coding_scale_init"])
    q = torch.round(state["anchor"].double() / grid).long() - checkpoint["origin"].long()
    shape = checkpoint["coord_shape"].long()
    index = gaussian_scale_index_for_scale(RECO_SCALE_INIT) + RECO_INDEX_GAIN * state["reco_scale_param"].float()
    sigma = indexed_gaussian_scale(index.round())
    bitstream = (run["dir"] / "scene.bin").read_bytes()
    stream = bitstream[-4 - int.from_bytes(bitstream[-4:], "little"):-4]
    levels, position = [], 0
    for level, size in enumerate(model_cfg["reco_blocks"]):
        blocks = torch.div(q, size, rounding_mode="floor")
        extent = torch.div(shape, size, rounding_mode="floor") + 1
        keys = (blocks[:, 0] * extent[1] + blocks[:, 1]) * extent[2] + blocks[:, 2]
        sent = torch.searchsorted(checkpoint["reco_keys"][level], torch.unique(keys))
        symbols = torch.round(state[f"reco_codes.{level}"][sent] * scale)
        length = int.from_bytes(stream[position:position + 4], "little")
        position += 4 + length
        levels.append({"blocks": len(sent), "nonzero": float((symbols != 0).double().mean()),
                       "sigma": [round(float(v), 2) for v in sigma[level]], "bytes": length})
    return {"levels": levels}


def stream_rows(data) -> list[str]:
    lines = ["| λ | 系 | " + " | ".join(f"{s} %" for s in STREAMS) + " |", "|---|---|" + "---|" * len(STREAMS)]
    for lam in LAMBDAS:
        for arm in ARMS:
            runs = [r for r in data[(arm, lam)] if r]
            if not runs:
                continue
            ledgers = [json.loads((r["dir"] / "ledger.json").read_text()) for r in runs]
            share = lambda k: np.mean([100 * l.get(k, 0) / l["total"] for l in ledgers])
            lines.append(f"| {lam} | {arm} | " + " | ".join(f"{share(s):.2f}" for s in STREAMS) + " |")
    return lines + [""]


def table() -> str:
    data = cells()
    lines = ["### 集計（`python -m gsclab.analysis.reco_training` が自動生成）", ""]
    lines += e014.arm_rows(data, ARMS, SEEDS)
    lines += ["streamの割合（全体に対する%、seed平均）：", ""] + stream_rows(data)
    usage = [(lam, seed, code_usage(r)) for lam in LAMBDAS for seed, r in zip(SEEDS["R1"], data[("R1", lam)]) if r]
    if usage:
        lines += ["コードの使われ方（R1、levelごと、送られるブロックについて：ブロック数／0でないシンボルの割合／学習したσ／streamのバイト数）：", ""]
        for lam, seed, u in usage:
            if u:
                lines.append(f"- λ={lam} seed {seed}：" + "；".join(
                    f"level {i}：{lv['blocks']:,}ブロック、{100 * lv['nonzero']:.1f}%、σ={lv['sigma']}、{lv['bytes']:,} B" for i, lv in enumerate(u["levels"])))
        lines.append("")
    complete = all(all(r is not None for r in runs) for runs in data.values())
    if not complete:
        return "\n".join(lines + ["- 判定：R1の6 runが揃ってから（事前規則）", ""]) + "\n"
    bd, q = e014.compare(data, "R1", "O0", SEEDS, np.random.default_rng(0))
    h16, small = e014.set_rule(bd, q)
    lines += ["| 比較 | PSNR（5〜95%） | SSIM（5〜95%） | LPIPS（5〜95%） |", "|---|---|---|---|", e014.comparison_row("R1 vs O0", bd, q), "",
              f"- H16（R1 vs O0：PSNR BD ≤ −5%、その95パーセンタイル < 0、SSIM・LPIPS ≤ 0）：{'成立' if h16 else '不成立'}",
              "- 判定：" + ("**ReCo-T（領域コード）をG3へ**" if h16 else
                           "**小さい改善**（Orbit-Tとの組み合わせを別ノートで設計）" if small else
                           "**この形のReCo-Tはno-go**（コードの使われ方とstreamの割合から原因を書く）"), ""]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
