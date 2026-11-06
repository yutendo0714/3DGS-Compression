# E009：Orbit-A — anchorごとの感度白色化基底（学習なしの実測）

- 作成：2026-11-03 01:49（目的・仮説・判定基準は結果を見る前に固定） / 状態：完了（H9・H9Bとも不成立。LPIPSは10/10 runで改善）
- W&B：group `E009`（job_type `analysis`）
- 位置付け：[研究計画 §4b（Phase 1R）](../RESEARCH_PLAN.md)。[E006](E006_orbit_sensitivity_rotation.md)の失敗から立てた別の仮説。

## 発端

E006で、描画感度に合わせた全anchor共通の回転＋方向別ステップは、4 runとも基準を満たさなかった。障害は、anchorごとにσの形（チャネル間の大小）が違うため、回転後の残差を因子化Gaussianモデルで符号化するコスト（混合コスト）が配分利得と同程度以上になることだった。

復号器は、COSAの文脈予測からanchorごとのσを持つ。そこで、σと全体の感度 S（描画画像の特徴に対するJacobianから作る行列 Σ JᵀJ）から、anchorごとに基底を作る。W = S^{γ/2}（行列式1に正規化）として、M_i = W·diag(σ_i²)·W の固有分解 M_i = V_i diag(μ_i) V_iᵀ を取り、y_i = V_iᵀ W r_i（r_iはステップ単位の残差）を等しいステップで符号化する。この基底では成分が独立なので、構成上、混合コストは0になる。高レート近似では、同じステップで全体のレートはCOSAと同じまま、Sで重み付けた歪みが下がる。同じ歪みでのレート利得は γ=1 で (C/2)·log₂(AM/GM(Sの固有値)) となり、σに依存しない。E006の4 runでは全体の4.3〜4.7%に当たる。低レート側（σの中央値は0.6〜1.2ステップ）でこれが実現するかは、測るまで分からない。

## 方法（学習なし）

- 対象：E005・E006と同じ4 run。
- 感度 S はE006と同じ推定（学習視点、Hutchinson、anchorごとの寄与を99.9%点で打ち切り）。
- 系（各系で β ∈ {0.8, 0.9, 1.0, 1.12, 1.25}）：
  - 基準：COSAそのもの（E006の基準と同じ）
  - Orbit-A γ=0.5、γ=1.0：上記の基底で、ステップ β（全方向で等しい）。符号長は、std sqrt(μ_i)/β の離散化Gaussian（COSAの128段のscale indexに丸める）のmodel bits。復元は r̂_i = W⁻¹ V_i (β·ŝ_i)、f̂ = μ + Δ·r̂。W（対称32×32）をFP16で課金する（528値）。
- 評価：E006と同じ（テスト視点、公式`evaluate_views`、指標ごとに基準の曲線に対するBD-rate）。
- 参考（判定に使わない）：高レート理論の利得 (C/2)·log₂( tr(S) / (g²·tr(S^{1−γ})) )（g² = det(S)^{γ/C}）。
- 注意：anchorごとの固有分解は浮動小数点で行う。int版の「機種をまたいだビット一致」を保つには、決定的な整数版が別に要る（この実験は同一環境で符号化側と復号側を同じ計算で再現するので、上限の実測として扱う）。復号時にanchor数 × 32×32の固有分解が増える。
- 実装：`gsclab.probes.orbit_adaptive`（表は`gsclab.analysis.orbit_rotation`を拡張）。

## 仮説と判定基準（事前固定）

各runについて、γ=0.5とγ=1.0のうちPSNRのBD-rateが小さい方を「最良系」とする。

- **H9**：4 run中3 run以上で、最良系のPSNR BD-rate ≤ −2%、かつ同じ系のSSIM・LPIPSのBD-rate ≤ 0。
- 判定：
  - H9成立 → Orbit-Aを学習を伴うPilotとして設計する（学習中にこの基底で符号化する。int版向けの決定的な実装も検討する）。
  - H9不成立 → anchorごとの基底でも、学習なしでは余地が見えないと記録し、何が残るかを書く。
- −2%は研究計画 §4bのふるい分けの基準。最終的な主張の基準（−5%）は変えない。

## 結論（Stage A、2026-11-03 02:09）

- **判定：H9不成立（1/4、drjohnsonのみ）**。基準系の確認は4 runとも満たした。
- γ=0.5が4 runすべてでγ=1より良い（理論はγ=1が高レートの最適だが、低レート側では部分的な白色化が良い）。γ=0.5のBD-rate：drjohnson PSNR −2.55%・SSIM −1.39%・LPIPS −1.36%、playroom `qat5k` −1.56%・−1.99%・−1.70%、playroom `seed1` −0.65%・−2.06%・−1.00%、bicycle +1.48%・−1.16%・−0.68%。
- 否定されたこと：学習なしのOrbit-Aで、PSNRの全体レートが一般に −2% 以上下がること（事前規則）。
- 見えた可能性：E006（全anchor共通の基底）と違い、**SSIM・LPIPSは4 runすべて、PSNRも3 runで改善**し、指標の向きがそろっている（E005のような「PSNRだけ」の効果ではない）。高レート理論の利得（γ=0.5で3.3〜3.7%）のうち、Deep Blendingでは3〜7割が実現している。bicycleのPSNRだけが悪化した理由は未解明。
- 同じ4 runを見ながらγなどを調整すると当てはめになるので、γ=0.5に固定し、まだ見ていないrunで確かめる（Stage B）。

## Stage B（2026-11-03 02:09、未見のrunを見る前に固定）

- 目的：Stage Aで見えた「3指標そろった改善」が、未見のrunでも同じ向きに出るかを確かめ、学習を伴うPilot（Orbit-Aの学習版）へ進むかを決める。
- 系：Orbit-A γ=0.5（固定）。方法はStage Aと同じ（`gsclab.probes.orbit_adaptive`。基準系とγ=1も同時に出るが、判定に使うのはγ=0.5だけ）。
- 対象：2026-11-03 02:09以降に完了する、latentが最終的に崩壊していないint版・xint版のrun（E004 Stage 1・2の各run、E001 garden・room以降の各点）。判定は、未見のrunが6本以上（うちMip-NeRF 360を1本以上）そろった時点で、そこまでのrunすべてで行う。
- **H9B**：未見のrunの75%以上で3指標のBD-rateがすべて ≤ 0、かつPSNRのBD-rateの平均が ≤ −1%。
- 判定：H9B成立 → Orbit-Aの学習版をPhase 1RのPilotとして設計する（float版から。int版の決定的な実装も設計する）。不成立 → 学習なしの改善はシーン限定または偶然の範囲と記録する。

## Stage Bの結論（2026-11-03 09:57、未見のrunが6本そろった時点）

- **判定：H9B不成立**。未見の6本で3指標のBD-rateがすべて ≤ 0 だったのは2本（33%、基準75%）。PSNRのBD-rateの平均は −1.16%（基準 −1%以下は満たす）。事前規則どおり、**学習なしのOrbit-Aの改善は「シーン限定または偶然の範囲」と記録する**。学習版のPilotへは、この規則では進まない。
- 観察（判定に使わない）：指標ごとに見ると向きがそろっている。LPIPSはStage Aの4本と未見の6本の**10/10すべてで改善**（−0.53〜−2.13%）、SSIMは9/10（悪化は+0.06%の1本）、PSNRは6/9（1本は高レート側で曲線の重なりが0.05 dB未満のため計算できない）。LPIPSが10本すべてで同じ向きになる確率は、効果がなければ0.5¹⁰ ≈ 0.001。知覚系の指標での小さな改善（1〜2%）は偶然とは考えにくい。PSNRで一貫しない理由は未解明。
- 否定されたこと：描画感度で白色化したanchorごとの基底による学習なしの再符号化で、PSNRの全体レートが一般に下がること。
- 残ること：
  - (a) 知覚系の指標（LPIPS・SSIM）での1〜2%の一貫した改善。主指標（PSNR）での改善ではなく、−5%の目標にも遠い。
  - (b) PSNRで一貫しない理由の候補：感度 S を全anchorで共有している（anchorごとの感度の違いを無視している）こと、βを振った5点の曲線のPSNRの幅（約0.1 dB）が狭く、BD-rateが不安定なこと。
  - (c) 学習版（この基底で符号化しながら特徴を学習し直す）。SHTC（学習時の変換符号化、HAC++比 −10〜−23%）がこの系統の余地を示しているが、本環境の監査では健全なCOSAの線形の相関（TC）は小さい（E002）。学習版で取れる大きさは未知。

### 判定後の追加run（2026-11-06 01:57追記、記述のみ。判定は変えない）

- 監視スクリプトは判定後もPhase BとE004 Stage 2のrunを調べ続け、Stage Aと合わせて計25本になった（未見21本）。
- 25本の集計（γ=0.5）：
  - LPIPSのBD-rateは25/25本で ≤ 0（平均 −1.11%）。
  - SSIMは22/25本で ≤ 0（平均 −1.26%）。
  - PSNRは、計算できた17本のうち11本で ≤ 0（平均 −0.93%）。
- 6本での判定時と同じ傾向になった。知覚系の指標では一貫して小さく改善し、PSNRでは一貫しない。崩壊しない設定のrun（E004のF2、計11本）でも同じだった。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.orbit_rotation` が自動生成）

BD-rateは基準（U = I、単一ステップ、βで振った5点）の曲線に対する全体ビットの変化（負なら得）。

| run | 系 | 追加ビット | BD-rate PSNR | BD-rate SSIM | BD-rate LPIPS | W&B |
|---|---|---|---|---|---|---|
| E001/deep_blending/drjohnson/int_lmb0.001 | adaptive_g0.5 | 8,448 | — | -1.30% | -0.72% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6rac251l) |
| E001/deep_blending/drjohnson/int_lmb0.001 | adaptive_g1 | 8,448 | — | -1.98% | -1.20% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6rac251l) |
| E001/deep_blending/drjohnson/int_lmb0.002 | adaptive_g0.5 | 8,448 | -3.14% | -1.22% | -1.05% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/a44p4gbi) |
| E001/deep_blending/drjohnson/int_lmb0.002 | adaptive_g1 | 8,448 | -2.57% | -1.80% | -0.58% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/a44p4gbi) |
| E001/deep_blending/drjohnson/int_lmb0.004 | adaptive_g0.5 | 8,448 | -2.55% | -1.39% | -1.36% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/87x9cy8s) |
| E001/deep_blending/drjohnson/int_lmb0.004 | adaptive_g1 | 8,448 | -2.33% | -1.06% | -1.33% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/87x9cy8s) |
| E001/deep_blending/drjohnson/int_lmb0.008 | adaptive_g0.5 | 8,448 | -1.86% | -3.09% | -1.58% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/txmidpmo) |
| E001/deep_blending/drjohnson/int_lmb0.008 | adaptive_g1 | 8,448 | -1.47% | -1.71% | +0.63% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/txmidpmo) |
| E001/deep_blending/drjohnson/int_lmb0.016 | adaptive_g0.5 | 8,448 | -0.63% | -1.78% | -1.46% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gk3nupi2) |
| E001/deep_blending/drjohnson/int_lmb0.016 | adaptive_g1 | 8,448 | — | — | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gk3nupi2) |
| E004/deep_blending/drjohnson/xint_lmb0.001_round_seed0 | adaptive_g0.5 | 8,448 | — | -1.49% | -0.69% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lj45hqrb) |
| E004/deep_blending/drjohnson/xint_lmb0.001_round_seed0 | adaptive_g1 | 8,448 | — | -2.07% | -2.61% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lj45hqrb) |
| E004/deep_blending/drjohnson/xint_lmb0.002_round_seed0 | adaptive_g0.5 | 8,448 | — | -1.88% | -0.77% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/cwz7c0ay) |
| E004/deep_blending/drjohnson/xint_lmb0.002_round_seed0 | adaptive_g1 | 8,448 | +0.20% | -2.09% | -0.52% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/cwz7c0ay) |
| E004/deep_blending/drjohnson/xint_lmb0.004_round_seed0 | adaptive_g0.5 | 8,448 | -1.98% | -0.88% | -1.54% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/du1veeac) |
| E004/deep_blending/drjohnson/xint_lmb0.004_round_seed0 | adaptive_g1 | 8,448 | — | -0.71% | -1.36% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/du1veeac) |
| E004/deep_blending/drjohnson/xint_lmb0.008_round_seed0 | adaptive_g0.5 | 8,448 | — | -1.24% | -0.74% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wlt8acbh) |
| E004/deep_blending/drjohnson/xint_lmb0.008_round_seed0 | adaptive_g1 | 8,448 | — | -1.68% | +0.29% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wlt8acbh) |
| E004/deep_blending/drjohnson/xint_lmb0.016_round_seed0 | adaptive_g0.5 | 8,448 | +0.26% | +0.17% | -1.06% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2pism2ys) |
| E004/deep_blending/drjohnson/xint_lmb0.016_round_seed0 | adaptive_g1 | 8,448 | — | -0.80% | +0.93% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2pism2ys) |
| E001/deep_blending/playroom/int_lmb0.001 | adaptive_g0.5 | 8,448 | — | -1.89% | -0.99% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wt578vzd) |
| E001/deep_blending/playroom/int_lmb0.001 | adaptive_g1 | 8,448 | — | -1.33% | -1.92% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wt578vzd) |
| E001/deep_blending/playroom/int_lmb0.002 | adaptive_g0.5 | 8,448 | +1.37% | +0.73% | -0.51% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1aqz9u3h) |
| E001/deep_blending/playroom/int_lmb0.002 | adaptive_g1 | 8,448 | +2.29% | -0.60% | -1.18% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1aqz9u3h) |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | adaptive_g0.5 | 8,448 | -1.56% | -1.99% | -1.70% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9qs217y9) |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | adaptive_g1 | 8,448 | +1.31% | -0.98% | -0.99% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9qs217y9) |
| E004/deep_blending/playroom/int_lmb0.004_qat5k_seed1 | adaptive_g0.5 | 8,448 | -3.09% | +0.06% | -1.88% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/p5ucyag8) |
| E004/deep_blending/playroom/int_lmb0.004_qat5k_seed1 | adaptive_g1 | 8,448 | -0.37% | +0.49% | -1.69% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/p5ucyag8) |
| E003/deep_blending/playroom/int_lmb0.004_seed1 | adaptive_g0.5 | 8,448 | -0.65% | -2.06% | -1.00% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7e1iqeuu) |
| E003/deep_blending/playroom/int_lmb0.004_seed1 | adaptive_g1 | 8,448 | +2.12% | -1.79% | -0.36% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7e1iqeuu) |
| E001/deep_blending/playroom/int_lmb0.016 | adaptive_g0.5 | 8,448 | — | -3.06% | -1.46% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/yugb4zwd) |
| E001/deep_blending/playroom/int_lmb0.016 | adaptive_g1 | 8,448 | — | — | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/yugb4zwd) |
| E004/deep_blending/playroom/xint_lmb0.001_round_seed0 | adaptive_g0.5 | 8,448 | — | -0.88% | -1.33% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pg1csubu) |
| E004/deep_blending/playroom/xint_lmb0.001_round_seed0 | adaptive_g1 | 8,448 | — | -1.18% | -1.85% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pg1csubu) |
| E004/deep_blending/playroom/xint_lmb0.002_round_seed0 | adaptive_g0.5 | 8,448 | — | -0.97% | -0.53% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/moskq3iw) |
| E004/deep_blending/playroom/xint_lmb0.002_round_seed0 | adaptive_g1 | 8,448 | — | -0.54% | -0.74% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/moskq3iw) |
| E004/deep_blending/playroom/xint_lmb0.004_round_seed0 | adaptive_g0.5 | 8,448 | +0.59% | -0.77% | -1.92% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7rmoka9i) |
| E004/deep_blending/playroom/xint_lmb0.004_round_seed0 | adaptive_g1 | 8,448 | +1.28% | -0.59% | -2.13% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7rmoka9i) |
| E004/deep_blending/playroom/xint_lmb0.004_round_seed1 | adaptive_g0.5 | 8,448 | -2.32% | -1.81% | -0.53% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0kvxeq8j) |
| E004/deep_blending/playroom/xint_lmb0.004_round_seed1 | adaptive_g1 | 8,448 | -0.84% | -0.93% | -0.66% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0kvxeq8j) |
| E004/deep_blending/playroom/xint_lmb0.008_round_seed0 | adaptive_g0.5 | 8,448 | -1.53% | -1.30% | -0.39% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sfkctl4h) |
| E004/deep_blending/playroom/xint_lmb0.008_round_seed0 | adaptive_g1 | 8,448 | +0.35% | -0.41% | +0.24% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sfkctl4h) |
| E004/deep_blending/playroom/xint_lmb0.016_round_seed0 | adaptive_g0.5 | 8,448 | +0.71% | -0.17% | -0.44% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lgs5cb6o) |
| E004/deep_blending/playroom/xint_lmb0.016_round_seed0 | adaptive_g1 | 8,448 | +2.84% | +0.25% | +2.01% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lgs5cb6o) |
| E001/mipnerf360/bicycle/int_lmb0.002 | adaptive_g0.5 | 8,448 | +1.48% | -1.16% | -0.68% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hk72i1lx) |
| E001/mipnerf360/bicycle/int_lmb0.002 | adaptive_g1 | 8,448 | — | -0.68% | -0.18% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hk72i1lx) |
| E001/mipnerf360/garden/int_lmb0.002 | adaptive_g0.5 | 8,448 | +0.56% | -0.70% | -1.30% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/orpl2ae1) |
| E001/mipnerf360/garden/int_lmb0.002 | adaptive_g1 | 8,448 | -0.47% | -1.00% | -1.18% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/orpl2ae1) |
| E001/mipnerf360/room/int_lmb0.002 | adaptive_g0.5 | 8,448 | -1.52% | -1.36% | -2.13% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4k3cbyty) |
| E001/mipnerf360/room/int_lmb0.002 | adaptive_g1 | 8,448 | -1.26% | -1.59% | -1.81% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4k3cbyty) |

高レート理論の利得（全体比%、判定に使わない）と前提の確認：

| run | adaptive_g0.5 | adaptive_g1 | 基準系の一致 |
|---|---|---|---|
| E001/deep_blending/drjohnson/int_lmb0.001 | 2.05 | 2.67 | yes |
| E001/deep_blending/drjohnson/int_lmb0.002 | 2.35 | 3.07 | yes |
| E001/deep_blending/drjohnson/int_lmb0.004 | 3.56 | 4.69 | yes |
| E001/deep_blending/drjohnson/int_lmb0.008 | 7.49 | 10.08 | yes |
| E001/deep_blending/drjohnson/int_lmb0.016 | 18.95 | 25.86 | yes |
| E004/deep_blending/drjohnson/xint_lmb0.001_round_seed0 | 1.96 | 2.57 | yes |
| E004/deep_blending/drjohnson/xint_lmb0.002_round_seed0 | 2.61 | 3.42 | yes |
| E004/deep_blending/drjohnson/xint_lmb0.004_round_seed0 | 3.46 | 4.57 | yes |
| E004/deep_blending/drjohnson/xint_lmb0.008_round_seed0 | 5.86 | 7.81 | yes |
| E004/deep_blending/drjohnson/xint_lmb0.016_round_seed0 | 10.03 | 13.48 | yes |
| E001/deep_blending/playroom/int_lmb0.001 | 1.69 | 2.21 | yes |
| E001/deep_blending/playroom/int_lmb0.002 | 2.06 | 2.68 | yes |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | 3.29 | 4.31 | yes |
| E004/deep_blending/playroom/int_lmb0.004_qat5k_seed1 | 2.66 | 3.49 | yes |
| E003/deep_blending/playroom/int_lmb0.004_seed1 | 3.35 | 4.38 | yes |
| E001/deep_blending/playroom/int_lmb0.016 | 14.46 | 19.73 | yes |
| E004/deep_blending/playroom/xint_lmb0.001_round_seed0 | 1.67 | 2.18 | yes |
| E004/deep_blending/playroom/xint_lmb0.002_round_seed0 | 2.04 | 2.66 | yes |
| E004/deep_blending/playroom/xint_lmb0.004_round_seed0 | 2.71 | 3.56 | yes |
| E004/deep_blending/playroom/xint_lmb0.004_round_seed1 | 2.62 | 3.43 | yes |
| E004/deep_blending/playroom/xint_lmb0.008_round_seed0 | 4.32 | 5.69 | yes |
| E004/deep_blending/playroom/xint_lmb0.016_round_seed0 | 6.73 | 8.92 | yes |
| E001/mipnerf360/bicycle/int_lmb0.002 | 3.67 | 4.73 | yes |
| E001/mipnerf360/garden/int_lmb0.002 | 1.19 | 1.57 | yes |
| E001/mipnerf360/room/int_lmb0.002 | 2.60 | 3.39 | yes |

- 最良系（PSNR BD-rate最小）：playroom/int_lmb0.004_qat5k adaptive_g0.5、playroom/int_lmb0.004_seed1 adaptive_g0.5、drjohnson/int_lmb0.004 adaptive_g0.5、bicycle/int_lmb0.002 adaptive_g0.5
- H9（PSNR BD-rate ≤ -2%、SSIM・LPIPS ≤ 0 が3/4 run以上）：不成立（1/4）
- Stage B（γ=0.5、未見のrun、完了順）：playroom/xint_lmb0.004_round_seed0（PSNR +0.59%・SSIM -0.77%・LPIPS -1.92%）、playroom/xint_lmb0.004_round_seed1（PSNR -2.32%・SSIM -1.81%・LPIPS -0.53%）、garden/int_lmb0.002（PSNR +0.56%・SSIM -0.70%・LPIPS -1.30%）、playroom/int_lmb0.004_qat5k_seed1（PSNR -3.09%・SSIM +0.06%・LPIPS -1.88%）、room/int_lmb0.002（PSNR -1.52%・SSIM -1.36%・LPIPS -2.13%）、playroom/int_lmb0.001（PSNR —・SSIM -1.89%・LPIPS -0.99%）、drjohnson/xint_lmb0.004_round_seed0（PSNR -1.98%・SSIM -0.88%・LPIPS -1.54%）、playroom/int_lmb0.002（PSNR +1.37%・SSIM +0.73%・LPIPS -0.51%）、playroom/xint_lmb0.001_round_seed0（PSNR —・SSIM -0.88%・LPIPS -1.33%）、playroom/xint_lmb0.002_round_seed0（PSNR —・SSIM -0.97%・LPIPS -0.53%）、playroom/int_lmb0.016（PSNR —・SSIM -3.06%・LPIPS -1.46%）、playroom/xint_lmb0.008_round_seed0（PSNR -1.53%・SSIM -1.30%・LPIPS -0.39%）、drjohnson/int_lmb0.001（PSNR —・SSIM -1.30%・LPIPS -0.72%）、playroom/xint_lmb0.016_round_seed0（PSNR +0.71%・SSIM -0.17%・LPIPS -0.44%）、drjohnson/int_lmb0.002（PSNR -3.14%・SSIM -1.22%・LPIPS -1.05%）、drjohnson/xint_lmb0.001_round_seed0（PSNR —・SSIM -1.49%・LPIPS -0.69%）、drjohnson/int_lmb0.008（PSNR -1.86%・SSIM -3.09%・LPIPS -1.58%）、drjohnson/xint_lmb0.002_round_seed0（PSNR —・SSIM -1.88%・LPIPS -0.77%）、drjohnson/int_lmb0.016（PSNR -0.63%・SSIM -1.78%・LPIPS -1.46%）、drjohnson/xint_lmb0.008_round_seed0（PSNR —・SSIM -1.24%・LPIPS -0.74%）、drjohnson/xint_lmb0.016_round_seed0（PSNR +0.26%・SSIM +0.17%・LPIPS -1.06%）
- H9B（6本で判定。3指標とも ≤ 0 のrunの割合 33%（基準75%以上）、PSNR BD-rateの平均 -1.16%（基準 −1%以下））：**不成立**
- 判定後の追加run（参考、判定は変えない）：15本
<!-- results:end -->
