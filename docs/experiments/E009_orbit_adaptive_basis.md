# E009：Orbit-A — anchorごとの感度白色化基底（学習なしの実測）

- 作成：2026-11-03 01:49（目的・仮説・判定基準は結果を見る前に固定） / 状態：実行中（tmux `e009`）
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

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.orbit_rotation` が自動生成）

BD-rateは基準（U = I、単一ステップ、βで振った5点）の曲線に対する全体ビットの変化（負なら得）。

| run | 系 | 追加ビット | BD-rate PSNR | BD-rate SSIM | BD-rate LPIPS | W&B |
|---|---|---|---|---|---|---|

高レート理論の利得（全体比%、判定に使わない）と前提の確認：

| run | adaptive_g0.5 | adaptive_g1 | 基準系の一致 |
|---|---|---|---|

- 判定：対象4 runが揃ってから（未完了：E003/deep_blending/playroom/int_lmb0.004_qat5k, E003/deep_blending/playroom/int_lmb0.004_seed1, E001/deep_blending/drjohnson/int_lmb0.004, E001/mipnerf360/bicycle/int_lmb0.002）
<!-- results:end -->
