# E007：Set-R — 同じanchor内のoffset集合の相関（学習なし）

- 作成：2026-11-03 01:25（目的・仮説・判定基準は結果を見る前に固定） / 状態：完了（H7不成立）
- W&B：group `E007`（job_type `analysis`）
- 位置付け：[研究計画 §4b（Phase 1R）](../RESEARCH_PLAN.md)。G1（[E002](E002_pilot0_headroom.md)）の判定は変えない。

## 発端

提案資料のDECISION_GATESでは、SetCOSAのG1は「K分布に偏りがある」ことと「Direct以外のgeometry codingが実際に効く」ことの2つである。E002で測ったのはslotラベルと順序の情報（上限は全体の1.5〜3.7%で、3案のうち最大）だけで、後者は測っていない。COSAは各active slotのoffset（3座標）を、文脈（幾何文脈・latent・位置スケール）だけから独立に符号化しており、同じanchorの他のoffsetを条件にしない。offset streamは全体の20〜30%を占める。Gaussian集合としての幾何（例：同じanchorのGaussianが局所的な面の上に並ぶ）が残っていれば、集合として符号化する余地がある。

## 方法（学習なし）

- 対象：[E005](E005_encode_time_steps.md)と同じ4 run。
- 各anchorのactive slotをslot番号の昇順に並べ、各offsetの標準化残差（symbol/σ、3座標）を、同じanchorで**先に復号したoffset**から予測する。入力は、先行slotのoffset値・標準化残差・mask（先行slot分のみ、他は0）、自分のslot番号、位置スケールとする（すべて復号器が持つ値）。
- 予測器：線形（ridge）と小MLP（64ユニット）。anchorの半分で学習し、残り半分で評価して全anchorへ換算する。予測器の重みはFP16で課金する（E002の異属性文脈と同じ`conditional_bits`）。
- 出力：offset streamのビット削減率、正味の削減（全体比）、先行slotを持つactive slotの割合。

## 仮説と判定基準（事前固定）

- **H7**：線形・MLPの良い方の正味の削減が、4 run中3 run以上で全体の1%以上。
- 判定：
  - H7成立 → 集合としてのoffset符号化（anchor内の自己回帰、またはSetCOSAの幾何符号化モード）をPhase 1Rの候補に残す。Setのラベル・順序の上限と合わせて5%に届くかを検討する。
  - H7不成立 → Setの幾何符号化側の余地も小さいと記録する。
- 1%は、研究計画 §4bの「対象streamが重ならない再定式化を組み合わせるときの各成分の下限」。

## 結論（2026-11-03 01:45）

- **判定：H7不成立（0/4）**。正味の削減は線形予測で全体の+0.03〜+0.21%。MLPは予測器の重みの課金で負になり、bicycleでは外挿で予測値が発散した（判定は良い方を使うので影響しない。異常として記録）。
- 解釈：COSAの文脈を条件にした後では、同じanchorのoffset同士はほぼ独立（R² 0.02〜0.06）。先行slotを持つactive slotはDeep Blendingで約60%、bicycleで34%（K=1のanchorが多い）。
- 否定されたこと：Setの「集合としての幾何符号化」のうち、anchor内のoffset相関を使う形の余地は小さい。
- 残ること：Setの符号化側の最大の余地は、slotラベル・順序の情報（E002、上限1.5〜3.7%）のまま。対象stream（mask・offsetの順序）が他案と重ならないので、組み合わせの成分として残す。実現にはslot-free描画の学習（E002で事前に書いたPilot 1の描画パリティ試験）が要る。描画速度（FPS）や可変個数の価値は、この種のプローブでは測れない。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.phase1r` が自動生成）

| run | active slot | 先行slotあり | offset stream（全体比） | 線形：R² / stream削減 / 正味（全体比） | MLP：R² / stream削減 / 正味（全体比） | W&B |
|---|---|---|---|---|---|---|
| E001/deep_blending/drjohnson/int_lmb0.004 | 273,817 | 59.5% | 29.9% | 0.044 / 0.63% / +0.16% | 0.056 / 0.33% / -0.54% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/m7p2lr13) |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | 215,634 | 59.7% | 28.5% | 0.056 / 0.81% / +0.20% | 0.072 / 0.87% / -0.57% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4dpw5a4m) |
| E003/deep_blending/playroom/int_lmb0.004_seed1 | 232,756 | 59.4% | 28.9% | 0.058 / 0.83% / +0.21% | 0.075 / 0.90% / -0.52% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3ebk15ws) |
| E001/mipnerf360/bicycle/int_lmb0.002 | 384,844 | 33.5% | 20.0% | 0.016 / 0.19% / +0.03% | 0.023 / -180968.77% / -36234.51% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kcy0ydtx) |

- 正味の削減（線形・MLPの良い方）：playroom +0.20%、playroom +0.21%、drjohnson +0.16%、bicycle +0.03%
- H7（1%以上が3/4 run以上）：不成立（0/4）
<!-- results:end -->
