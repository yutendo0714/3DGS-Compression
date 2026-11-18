"""E030 table (Set-R, stage A): the rank-labelled Scaffold-GS 15K on playroom against the official one, gate G30a.

    python -m gsclab.analysis.set_rank            # update the note
    python -m gsclab.analysis.set_rank --gate     # exit 0 if G30a holds, 1 if not, 2 if the run is missing

Rules: docs/experiments/E030_set_rank.md. Descriptive: SSIM, LPIPS, anchors, training time, and the share of
offsets whose rank differs from their slot index in the final checkpoint (for the official checkpoint the rank
means nothing to its renderer; it shows how far trained offsets are from slot order).
"""
import argparse
import json
import sys

import numpy as np
import torch

from ..models.rank_labels import relabelled_share
from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, read_results, replace_block

NOTE = NOTES / "E030_set_rank.md"
SCENE = ("deep_blending", "playroom")
RANK = OUTPUTS / "scaffold15k_rank" / SCENE[0] / SCENE[1]
OFFICIAL = OUTPUTS / "scaffold15k" / SCENE[0] / SCENE[1]
SLOT_FREE = OUTPUTS / "scaffold15k_set_uniform" / SCENE[0] / SCENE[1]     # E015's slot-free head, for reference
G30A_PSNR = 30.944                      # official Scaffold-GS 15K test PSNR 31.044 - 0.10 dB (pre-registered)


def gate() -> bool | None:
    """G30a: test PSNR of the rank-labelled Scaffold-GS 15K >= G30A_PSNR (None: not finished)."""
    if not (RANK / "results.json").exists():
        return None
    return read_results(RANK / "results.json")["PSNR"] >= G30A_PSNR


def checkpoint_offsets(run):
    """(offsets (N, K, 3), offset scaling (N, 3)) of a Scaffold-GS 15K checkpoint."""
    from plyfile import PlyData

    vertex = PlyData.read(str(run / "point_cloud" / "iteration_15000" / "point_cloud.ply")).elements[0]
    names = sorted((p.name for p in vertex.properties if p.name.startswith("f_offset_")), key=lambda n: int(n.split("_")[-1]))
    flat = np.stack([np.asarray(vertex[n], dtype=np.float32) for n in names], 1)
    offsets = flat.reshape(flat.shape[0], 3, len(names) // 3).transpose(0, 2, 1)       # saved as (N, 3, K)
    scaling = np.exp(np.stack([np.asarray(vertex[f"scale_{i}"], dtype=np.float32) for i in range(3)], 1))
    return torch.from_numpy(np.ascontiguousarray(offsets)), torch.from_numpy(scaling)


def wandb_link(run) -> str:
    launch = run / "launch.json"
    url = json.loads(launch.read_text()).get("wandb", {}).get("url") if launch.exists() else None
    return f"[W&B]({url})" if url else "—"


def row(label: str, run) -> str:
    if not (run / "results.json").exists():
        return f"| {label} | — | — | — | — | — | — | — |"
    s = read_results(run / "results.json")
    share = relabelled_share(*checkpoint_offsets(run))
    return (f"| {label} | {s['PSNR']:.3f} | {s['SSIM']:.4f} | {s['LPIPS']:.4f} | {s['anchors']:,} | "
            f"{s.get('train_seconds', float('nan')):,.0f} | {100 * share:.1f}% | {wandb_link(run)} |")


def table() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.set_rank` が自動生成。playroom、seed 0、Scaffold-GS 15K）", "",
             "| renderer | PSNR | SSIM | LPIPS | anchors | 学習の秒数 | 順位がslotの番号と違うoffset | W&B |",
             "|---|---|---|---|---|---|---|---|",
             row("順位のラベル（E030）", RANK), row("公式（E000）", OFFICIAL),
             row("slot無しの共有ヘッド＋uniform初期化（E015、参考）", SLOT_FREE), ""]
    g = gate()
    if g is None:
        lines.append("- G30a：段階Aの結果待ち")
    else:
        lines.append(f"- G30a（テストPSNR ≥ {G30A_PSNR:.3f} dB）：" + ("**成立** → 段階B（COSAの段）を別のノートで設計する" if g
                     else "**不成立** → 順位のrendererは、Scaffold-GSの段で画質に届かない。この形のSet-Rは閉じる"))
    return "\n".join(lines) + "\n\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gate", action="store_true", help="only check G30a (exit 0 holds / 1 fails / 2 missing)")
    args = parser.parse_args(argv)
    if args.gate:
        g = gate()
        print(f"[set_rank] G30a: {'missing' if g is None else 'holds' if g else 'fails'}", flush=True)
        return 2 if g is None else 0 if g else 1
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
