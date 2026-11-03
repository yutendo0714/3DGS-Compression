# E005：符号化時のステップ調整 — 学習後に量子化ステップを変えるとλ曲線より得か（指標依存性）

- 作成：2026-11-03 00:15（目的・仮説・判定基準は結果を見る前に固定。その後、コミット前にパイプラインの動作確認として qat5k で対照（β=1）と特徴β=0.9 の1点だけを実行した。基準はその後も変えていない） / 状態：完了（H5不成立、Stage Bは行わない）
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

## 結論（Stage A完了、2026-11-03 00:55）

- **判定：H5不成立（r_PSNR ≤ 0.97は2/4 run）、H5′不成立（1/4）→ 事前規則どおり「実bitstreamでは余地なし」として終了する**（Stage Bは行わない）。4 runとも β=1 の再符号化は元の`scene.bin`とバイト一致した。
- 事前に書いた理由の想定（「indexの付け替えやmodel bitsによる過大評価」）は当たっていない。playroom `qat5k`の特徴β=0.9は実bitstreamで +3.08%・+0.043 dB で、model bitsの推定（+2.82%）とほぼ同じ（indexを付け替えないことによる損は0.26ポイント）。不成立の理由はシーン依存性である。playroomの2 runではステップを細かくすると r_PSNR ≈ 0.95 だが、drjohnson・bicycleでは細かくしても得にならない（最良はどちらもβ=1.12で、r_PSNR 1.014・0.991）。
- playroomでもPSNRだけの効果：r_PSNR ≈ 0.95 の点で r_LPIPS は1.02〜1.04（LPIPSではλ曲線より悪い）。
- ステップを粗くする方向（β=1.12）は、bicycleで3指標とも r ≈ 0.98〜0.99、drjohnsonでSSIM・LPIPSが0.98〜0.995。ただしPSNRの対応差の標準誤差（0.01〜0.02 dB）は傾き換算で2〜3%に当たり、この1〜2%は誤差の範囲。
- Gaussスケール（記述のみ）：β=0.8〜0.9で r_PSNR 0.97〜1.00、r_SSIM 0.99〜1.01、r_LPIPS 1.00〜1.01。一般的な利得ではない。
- まとめ：**学習で決まったステップは、シーン・指標をまたいでλ曲線とほぼ同じ効率**で、ずれは誤差程度か指標間のトレードオフ。COSAの学習後に符号化側だけでステップを調整しても、一般的な改善にはならない。E002追加分析5の「数%得られる可能性（未検証）」はこれで検証した（playroomだけのPSNR上の効果）。

## 結果

<!-- results:start -->
### Stage A 集計（`python -m gsclab.analysis.encode_steps` が自動生成）

r_m＝同指標換算サイズ比（λ曲線より効率的なら < 1）。Δはテスト視点ごとの対応差（β=1比）の平均 ± 標準誤差。

| run | 属性 | β | 全体 B | サイズ比 | ΔPSNR | ΔSSIM | ΔLPIPS | r_PSNR | r_SSIM | r_LPIPS | r（割線の傾き、参考：PSNR / SSIM / LPIPS） | 対照一致 | W&B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E001/deep_blending/drjohnson/int_lmb0.004 | none | 1 | 1,750,595 | 1.0000 | +0.0000 ± 0.0000 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | 1.000 | 1.000 | 1.000 | 1.000 / 1.000 / 1.000 | yes | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kn8ov66i) |
| E001/deep_blending/drjohnson/int_lmb0.004 | feat | 0.8 | 1,891,431 | 1.0805 | +0.0510 ± 0.0188 | +0.00075 ± 0.00008 | -0.00096 ± 0.00012 | 1.034 | 1.033 | 1.056 | 1.002 / 1.022 / 1.050 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kn8ov66i) |
| E001/deep_blending/drjohnson/int_lmb0.004 | feat | 0.9 | 1,809,328 | 1.0336 | +0.0158 ± 0.0187 | +0.00042 ± 0.00011 | -0.00043 ± 0.00011 | 1.020 | 1.008 | 1.023 | 1.010 / 1.002 / 1.020 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kn8ov66i) |
| E001/deep_blending/drjohnson/int_lmb0.004 | feat | 1.12 | 1,699,624 | 0.9709 | -0.0500 ± 0.0179 | -0.00042 ± 0.00009 | +0.00054 ± 0.00012 | 1.014 | 0.995 | 0.983 | 1.045 / 1.001 / 0.987 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kn8ov66i) |
| E001/deep_blending/drjohnson/int_lmb0.004 | gaussian_scaling | 0.8 | 1,767,197 | 1.0095 | +0.0125 ± 0.0066 | +0.00008 ± 0.00004 | -0.00015 ± 0.00006 | 0.999 | 1.005 | 1.006 | 0.991 / 1.004 / 1.005 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kn8ov66i) |
| E001/deep_blending/drjohnson/int_lmb0.004 | gaussian_scaling | 0.9 | 1,757,547 | 1.0040 | +0.0088 ± 0.0081 | +0.00004 ± 0.00004 | -0.00010 ± 0.00005 | 0.996 | 1.002 | 1.002 | 0.991 / 1.001 / 1.001 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kn8ov66i) |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | none | 1 | 1,370,704 | 1.0000 | +0.0000 ± 0.0000 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | 1.000 | 1.000 | 1.000 | 1.000 / 1.000 / 1.000 | yes | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sftc6wyd) |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | feat | 0.8 | 1,473,227 | 1.0748 | +0.0460 ± 0.0179 | +0.00047 ± 0.00008 | -0.00041 ± 0.00014 | 0.984 | 1.014 | 1.057 | 0.984 / 1.015 / 1.059 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sftc6wyd) |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | feat | 0.9 | 1,412,985 | 1.0308 | +0.0433 ± 0.0164 | +0.00031 ± 0.00007 | -0.00025 ± 0.00013 | 0.949 | 0.992 | 1.020 | 0.948 / 0.993 / 1.021 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sftc6wyd) |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | feat | 1.12 | 1,334,795 | 0.9738 | -0.0438 ± 0.0188 | -0.00046 ± 0.00012 | +0.00058 ± 0.00012 | 1.059 | 1.032 | 0.997 | 1.060 / 1.030 / 0.994 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sftc6wyd) |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | gaussian_scaling | 0.8 | 1,383,690 | 1.0095 | +0.0167 ± 0.0107 | +0.00014 ± 0.00003 | -0.00009 ± 0.00006 | 0.978 | 0.992 | 1.006 | 0.978 / 0.992 / 1.006 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sftc6wyd) |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | gaussian_scaling | 0.9 | 1,376,136 | 1.0040 | +0.0135 ± 0.0141 | +0.00006 ± 0.00007 | -0.00004 ± 0.00006 | 0.978 | 0.996 | 1.003 | 0.978 / 0.996 / 1.003 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sftc6wyd) |
| E003/deep_blending/playroom/int_lmb0.004_seed1 | none | 1 | 1,441,760 | 1.0000 | +0.0000 ± 0.0000 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | 1.000 | 1.000 | 1.000 | 1.000 / 1.000 / 1.000 | yes | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/36vhktxe) |
| E003/deep_blending/playroom/int_lmb0.004_seed1 | feat | 0.8 | 1,553,394 | 1.0774 | +0.0631 ± 0.0141 | +0.00069 ± 0.00011 | -0.00084 ± 0.00012 | 0.953 | 0.991 | 1.043 | 0.954 / 0.992 / 1.045 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/36vhktxe) |
| E003/deep_blending/playroom/int_lmb0.004_seed1 | feat | 0.9 | 1,488,039 | 1.0321 | +0.0178 ± 0.0113 | +0.00025 ± 0.00007 | -0.00031 ± 0.00012 | 0.997 | 1.002 | 1.020 | 0.997 / 1.002 / 1.021 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/36vhktxe) |
| E003/deep_blending/playroom/int_lmb0.004_seed1 | feat | 1.12 | 1,401,932 | 0.9724 | -0.0540 ± 0.0188 | -0.00052 ± 0.00011 | +0.00042 ± 0.00010 | 1.080 | 1.036 | 0.988 | 1.079 / 1.035 / 0.987 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/36vhktxe) |
| E003/deep_blending/playroom/int_lmb0.004_seed1 | gaussian_scaling | 0.8 | 1,456,264 | 1.0101 | +0.0189 ± 0.0089 | +0.00008 ± 0.00005 | -0.00007 ± 0.00005 | 0.974 | 1.000 | 1.007 | 0.974 / 1.000 / 1.008 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/36vhktxe) |
| E003/deep_blending/playroom/int_lmb0.004_seed1 | gaussian_scaling | 0.9 | 1,447,815 | 1.0042 | +0.0110 ± 0.0128 | +0.00005 ± 0.00008 | -0.00011 ± 0.00006 | 0.983 | 0.998 | 1.000 | 0.983 / 0.998 / 1.000 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/36vhktxe) |
| E001/mipnerf360/bicycle/int_lmb0.002 | none | 1 | 4,150,854 | 1.0000 | +0.0000 ± 0.0000 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | 1.000 | 1.000 | 1.000 | 1.000 / 1.000 / 1.000 | yes | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sqoe2tou) |
| E001/mipnerf360/bicycle/int_lmb0.002 | feat | 0.8 | 4,451,079 | 1.0723 | +0.0174 ± 0.0100 | +0.00131 ± 0.00011 | -0.00077 ± 0.00008 | 1.051 | 1.055 | 1.062 | 1.042 / 1.048 / 1.061 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sqoe2tou) |
| E001/mipnerf360/bicycle/int_lmb0.002 | feat | 0.9 | 4,275,279 | 1.0300 | +0.0109 ± 0.0105 | +0.00082 ± 0.00013 | -0.00038 ± 0.00007 | 1.017 | 1.019 | 1.025 | 1.011 / 1.016 / 1.025 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sqoe2tou) |
| E001/mipnerf360/bicycle/int_lmb0.002 | feat | 1.12 | 4,044,528 | 0.9744 | -0.0142 ± 0.0102 | -0.00064 ± 0.00016 | +0.00057 ± 0.00010 | 0.991 | 0.982 | 0.981 | 0.998 / 0.985 / 0.982 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sqoe2tou) |
| E001/mipnerf360/bicycle/int_lmb0.002 | gaussian_scaling | 0.8 | 4,190,447 | 1.0095 | +0.0149 ± 0.0051 | +0.00020 ± 0.00003 | -0.00010 ± 0.00003 | 0.992 | 1.007 | 1.008 | 0.985 / 1.006 / 1.008 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sqoe2tou) |
| E001/mipnerf360/bicycle/int_lmb0.002 | gaussian_scaling | 0.9 | 4,167,383 | 1.0040 | +0.0085 ± 0.0077 | +0.00005 ± 0.00009 | +0.00001 ± 0.00003 | 0.994 | 1.003 | 1.004 | 0.990 / 1.003 / 1.004 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sqoe2tou) |

- 最良β（特徴、r_PSNR最小）：playroom/int_lmb0.004_qat5k β=0.9（r_PSNR 0.949、r_SSIM 0.992、r_LPIPS 1.020）、playroom/int_lmb0.004_seed1 β=0.8（r_PSNR 0.953、r_SSIM 0.991、r_LPIPS 1.043）、drjohnson/int_lmb0.004 β=1.12（r_PSNR 1.014、r_SSIM 0.995、r_LPIPS 0.983）、bicycle/int_lmb0.002 β=1.12（r_PSNR 0.991、r_SSIM 0.982、r_LPIPS 0.981）
- H5（r_PSNR ≤ 0.97が3/4 run以上）：不成立（2/4）
- H5′（加えて r_SSIM・r_LPIPS ≤ 0.99が3/4 run以上）：不成立（1/4）
- 事前規則による結論：**実bitstreamでは余地なし**として終了
<!-- results:end -->
