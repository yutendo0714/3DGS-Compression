# E005：符号化時のステップ調整 — 学習後に量子化ステップを変えるとλ曲線より得か（指標依存性）

- 作成：2026-11-03 00:15（目的・仮説・判定基準は結果を見る前に固定。その後、コミット前にパイプラインの動作確認として qat5k で対照（β=1）と特徴β=0.9 の1点だけを実行した。基準はその後も変えていない） / 状態：Stage A 実行中（tmux `e005`）
- W&B：group `E005`（job_type `analysis`）
- 発端：[E002](E002_pilot0_headroom.md)追加分析5。latentが健全なint版（E003 `qat5k`、playroom λ=0.004）で特徴のステップを学習後に細かくすると、0.1 dBあたり約6.5%のレート増でPSNRが上がった（model bitsでの推定、確率モデルのindexを新しいステップへ付け替えた値）。λを変えて学習し直す曲線（論文float、playroom付近）は0.1 dBあたり約18%。学習の歪み項はL1+D-SSIMでPSNR（MSE）と異なる。

## 目的

1. 実bitstreamで同じ傾向が出るか。公式の復号器をそのまま使い、確率モデルのindexは変えない（符号化側だけの変更。ステップはbitstreamに入っているので公式復号器で復号できる）。
2. SSIM・LPIPSでも同じか。全指標で得ならRDの余地、PSNRだけなら指標間のトレードオフ。

## 方法

- 学習済みcheckpointの`log_<属性>_coding_scale`に ln(1/β) を足し（ステップ×β）、公式の`compress()`で符号化、公式の`decompress()`で復号し、公式の`evaluate_views`（8bit量子化した描画、PSNR・SSIM・LPIPS-VGG、テスト視点）で評価する。サイズは`len(scene.bin)`。
- 属性とβ：特徴 β ∈ {0.8, 0.9, 1.12}、Gaussスケール β ∈ {0.8, 0.9}。対照として β=1 の再符号化が元の`scene.bin`とバイト一致することを確かめる。
- 対象：latentが最終的に崩壊していないint版の4 run。E003 `int_lmb0.004_qat5k`（playroom）、E003 `int_lmb0.004_seed1`（playroom）、E001 drjohnson λ=0.004、E001 bicycle λ=0.002。garden・roomのE001が終わったら参考として追加する（判定はこの4 runで行う）。
- 実装：`gsclab.probes.encode_steps`（GPU）、`gsclab.analysis.encode_steps`（表と判定）。

## 評価量

- 指標 m ∈ {PSNR, SSIM, LPIPS} ごとに、λ曲線の局所傾き k_m = d ln(サイズ)/d m を論文float曲線（シーン別、PCHIP、元のrunの指標値で評価、曲線の範囲へクリップ）から取る。E003の同PSNR換算と同じ扱い。LPIPSは小さいほど良いので k_LPIPS < 0。
- 同指標換算サイズ比 r_m(β) = （サイズ比）× exp(−k_m · Δm)。r_m < 1 なら、その指標でλ曲線より効率的。
- 視点ごとの対応差（Δm の平均 ± 標準誤差）を併記する。
- 参考（判定に使わない）：同じλの前後2点の割線で求めた傾きによる r_m。特徴β=0.9について、実bitstreamのサイズ変化と追加分析5のmodel bits推定の比。

## 仮説と判定基準（事前固定）

各runについて、特徴のβのうち r_PSNR が最小のものを「最良β」とする。

- **H5（PSNRでの余地）**：4 run中3 run以上で、最良βの r_PSNR ≤ 0.97。
- **H5′（指標によらない余地）**：H5が成り立ち、かつ最良βで r_SSIM ≤ 0.99 と r_LPIPS ≤ 0.99 の両方を満たすrunが4 run中3 run以上。
- 判定：
  - H5′成立 → 「学習後のステップは全指標でRD最適より粗い」としてStage B（5点曲線でのBD-rate）へ進む。
  - H5成立・H5′不成立 → 「PSNRだけの効果（指標間のトレードオフ）」と記録して終了する。ベースライン比較では、PSNRでのRDが符号化時のステップ選択に敏感であることを注記する。
  - H5不成立 → 実bitstreamでは余地なしとして終了する（追加分析5の推定はindexの付け替えやmodel bitsによる過大評価）。
- 前提条件：β=1 の再符号化が元の`scene.bin`とバイト一致しない場合は、差の原因が分かるまで判定しない。
- Gaussスケールの結果は記述のみ（判定に使わない）。

## Stage B（H5′成立時のみ。Stage Aの結果を見て設計し、ここに追記してから実行）

latentが健全な5点曲線（E004 Stage 2）の各点でβを振り、β付きの点を含む凸包とλ曲線のBD-rateを指標ごとに比べる。

## 結果

<!-- results:start -->
### Stage A 集計（`python -m gsclab.analysis.encode_steps` が自動生成）

r_m＝同指標換算サイズ比（λ曲線より効率的なら < 1）。Δはテスト視点ごとの対応差（β=1比）の平均 ± 標準誤差。

| run | 属性 | β | 全体 B | サイズ比 | ΔPSNR | ΔSSIM | ΔLPIPS | r_PSNR | r_SSIM | r_LPIPS | r（割線の傾き、参考：PSNR / SSIM / LPIPS） | 対照一致 | W&B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E003/deep_blending/playroom/int_lmb0.004_qat5k | none | 1 | 1,370,704 | 1.0000 | +0.0000 ± 0.0000 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | 1.000 | 1.000 | 1.000 | 1.000 / 1.000 / 1.000 | yes | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sftc6wyd) |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | feat | 0.8 | 1,473,227 | 1.0748 | +0.0460 ± 0.0179 | +0.00047 ± 0.00008 | -0.00041 ± 0.00014 | 0.984 | 1.014 | 1.057 | 0.984 / 1.015 / 1.059 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sftc6wyd) |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | feat | 0.9 | 1,412,985 | 1.0308 | +0.0433 ± 0.0164 | +0.00031 ± 0.00007 | -0.00025 ± 0.00013 | 0.949 | 0.992 | 1.020 | 0.948 / 0.993 / 1.021 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sftc6wyd) |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | feat | 1.12 | 1,334,795 | 0.9738 | -0.0438 ± 0.0188 | -0.00046 ± 0.00012 | +0.00058 ± 0.00012 | 1.059 | 1.032 | 0.997 | 1.060 / 1.030 / 0.994 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sftc6wyd) |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | gaussian_scaling | 0.8 | 1,383,690 | 1.0095 | +0.0167 ± 0.0107 | +0.00014 ± 0.00003 | -0.00009 ± 0.00006 | 0.978 | 0.992 | 1.006 | 0.978 / 0.992 / 1.006 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sftc6wyd) |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | gaussian_scaling | 0.9 | 1,376,136 | 1.0040 | +0.0135 ± 0.0141 | +0.00006 ± 0.00007 | -0.00004 ± 0.00006 | 0.978 | 0.996 | 1.003 | 0.978 / 0.996 / 1.003 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sftc6wyd) |

- 判定：対象4 runが揃ってから（未完了：E003/deep_blending/playroom/int_lmb0.004_seed1, E001/deep_blending/drjohnson/int_lmb0.004, E001/mipnerf360/bicycle/int_lmb0.002）
<!-- results:end -->
