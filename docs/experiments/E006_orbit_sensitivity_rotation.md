# E006：Orbit-R — 描画感度に合わせた回転＋方向別ステップ（学習なしの実測）

- 作成：2026-11-03 01:20（目的・仮説・判定基準は結果を見る前に固定） / 状態：実行中（tmux `e006`）
- W&B：group `E006`（job_type `analysis`）
- 位置付け：[研究計画 §4b（Phase 1R）](../RESEARCH_PLAN.md)。G1（[E002](E002_pilot0_headroom.md)）の判定は変えない。

## 発端

G1でOrbitは「相関除去の回転（標準化残差のTC）」と「対角のステップ再配分」を別々に測り、どちらも小さかった（対角配分はE002追加分析4で実測しても利得なし）。Orbitの中心命題は、量子化誤差を描画感度に合わせて整形する座標の選択であり、回転と配分を同時に選ぶ。E001の3 runで、集約した描画感度行列 S = Σ_i J_iᵀJ_i（J_i は描画画像のanchor iの特徴に対するJacobian）の固有値の最大/最小は11〜14で、対角成分の最大/最小（2.6〜6）より大きい。対角配分では使えない構造が非対角に残っている。一方で回転すると、COSAの因子化Gaussianモデルで符号化するコスト（チャネルの混合）が増える。正味は測るまで分からない。

## 方法（学習なし）

- 対象：[E005](E005_encode_time_steps.md)と同じ4 run（latentが最終的に崩壊していないint版）。E003 `int_lmb0.004_qat5k`、E003 `int_lmb0.004_seed1`、E001 drjohnson λ=0.004、E001 bicycle λ=0.002。gardenは終わり次第、参考として追加する（判定はこの4 runで行う）。
- 感度：**学習視点**（4枚に1枚）でHutchinson（Rademacher 2本）により S を推定する。外れanchor（非決定的なbackward、E002追加分析3）の対策として、各anchorの寄与（感度の対角和）を99.9%点で打ち切った重みで S を作る。固有分解 S = U Λ Uᵀ。
- 符号化：特徴を y = Uᵀf に回す。予測平均 ν = Uᵀμ、方向jのstd τ_ij = sqrt(Σ_k U_kj² σ_ik²)（σ_ik はCOSAが予測したチャネル別std。復号器でも同じ計算ができる）。方向別ステップ Δ·β·c_j、c_j = (λ_j / GM(λ))^(−α/2)。符号長は、平均 ν・std τ/c の離散化Gaussian（COSAの128段のscale indexに丸める）のmodel bits。U（32×32）と c をFP16で課金する。他のstreamは変えない。
- 復号：f̂ = U ŷ で描画する（描画MLPの第1層へUを吸収するのと浮動小数点で等価）。
- 系（各系で β ∈ {0.8, 0.9, 1.0, 1.12, 1.25}）：
  - 基準：U = I、α = 0（COSAそのもの）
  - KLT回転のみ：U = 残差（symbol単位）の共分散の固有基底、α = 0（G1で測ったTC型の回転）
  - 感度回転のみ：U = S の固有基底、α = 0
  - 感度回転＋配分：α = 0.5、α = 1.0
- 評価：テスト視点、公式`evaluate_views`（PSNR・SSIM・LPIPS）。各系の5点の曲線について、基準の曲線に対するBD-rate（PCHIP、共通区間、全体ビット）を指標ごとに求める（LPIPSは符号を反転して積分）。
- 参考（判定に使わない）：高レート理論の値。配分利得 (C/2)·log2(AM/GM(λ))、対角での同じ量、混合コスト mean_i ½ Σ_j log2(τ_ij² / σ_ij²)（bits/anchor と全体比）。
- 実装：`gsclab.probes.orbit_rotation`、`gsclab.analysis.orbit_rotation`。

## 仮説と判定基準（事前固定）

各runについて、感度回転＋配分の2系（α=0.5、1.0）のうちPSNRのBD-rateが小さい方を「最良系」とする。

- **H6**：4 run中3 run以上で、最良系のPSNR BD-rate ≤ −2%、かつ同じ系のSSIM・LPIPSのBD-rate ≤ 0。
- 判定：
  - H6成立 → Orbit-Rの学習版（Uを学習の途中で固定し、方向別ステップで学習を続ける）をPhase 1RのPilotとして設計する。
  - H6不成立 → 回転と配分を同時に選んでも学習なしでは余地が見えないと記録する。Orbitに残るのは学習経路の違い（研究計画 §2の(c)）だけになる。
- −2%は学習を伴うPilotへ進むかのふるい分けの基準で、最終的な主張の基準（−5%）は変えない。
- 前提：基準系（U = I、β = 1）のmodel bitsが元の特徴streamのmodel bitsと一致し（相対1e-6以内）、描画PSNRが元のrunと一致すること（差 < 0.001 dB）。満たさなければ判定しない。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.orbit_rotation` が自動生成）

BD-rateは基準（U = I、単一ステップ、βで振った5点）の曲線に対する全体ビットの変化（負なら得）。

| run | 系 | 追加ビット | BD-rate PSNR | BD-rate SSIM | BD-rate LPIPS | W&B |
|---|---|---|---|---|---|---|
| E003/deep_blending/playroom/int_lmb0.004_qat5k | klt | 16,384 | +3.73% | +2.32% | +2.89% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rrika8tf) |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | sensitivity | 16,384 | +3.59% | +3.27% | +3.41% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rrika8tf) |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | sensitivity_a0.5 | 16,896 | +3.12% | +1.47% | +1.19% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rrika8tf) |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | sensitivity_a1 | 16,896 | +5.40% | +1.53% | +1.05% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rrika8tf) |
| E003/deep_blending/playroom/int_lmb0.004_seed1 | klt | 16,384 | +0.33% | -0.87% | +1.31% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/o7kmg6oh) |
| E003/deep_blending/playroom/int_lmb0.004_seed1 | sensitivity | 16,384 | +1.70% | +1.08% | +2.80% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/o7kmg6oh) |
| E003/deep_blending/playroom/int_lmb0.004_seed1 | sensitivity_a0.5 | 16,896 | +1.64% | -0.36% | +1.44% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/o7kmg6oh) |
| E003/deep_blending/playroom/int_lmb0.004_seed1 | sensitivity_a1 | 16,896 | +1.37% | -0.36% | +1.61% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/o7kmg6oh) |

高レート理論の参考値（全体比%、判定に使わない）と前提の確認：

| run | 感度の固有値 max/min | 対角 max/min | 配分利得（固有基底） | 配分利得（対角） | 混合コスト（感度基底） | 混合コスト（KLT） | 基準系の一致 |
|---|---|---|---|---|---|---|---|
| E003/deep_blending/playroom/int_lmb0.004_qat5k | 13.0 | 2.2 | 4.31 | 0.36 | 3.66 | 3.00 | yes |
| E003/deep_blending/playroom/int_lmb0.004_seed1 | 12.8 | 2.8 | 4.39 | 0.65 | 3.54 | 3.06 | yes |

- 判定：対象4 runが揃ってから（未完了：E001/deep_blending/drjohnson/int_lmb0.004, E001/mipnerf360/bicycle/int_lmb0.002）
<!-- results:end -->
