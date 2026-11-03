# E008：ReCo-R — latent・offset・Gaussスケールの共有構造（学習なし）

- 作成：2026-11-03 01:30（目的・仮説・判定基準は結果を見る前に固定） / 状態：Stage A完了（H8不成立）、Stage Bは健全な高レート点を待つ
- W&B：group `E008`（job_type `analysis`）
- 位置付け：[研究計画 §4b（Phase 1R）](../RESEARCH_PLAN.md)。G1（[E002](E002_pilot0_headroom.md)）の判定は変えない。

## 発端

G1で測ったReCoは、特徴の残差に対する平均シフト型prototype（ReCo-A）だけで、latentが健全なモデルでは正味ほぼ0だった。一方、latentが崩壊したモデルでは、特徴の共有構造の上限が大きかった（playroom 2.13%）。latentが領域の共通情報を運んでいると考えられる。そうであれば、ReCoの「共通構造を一度送り、各anchorは差分だけ送る」発想は、特徴ではなく**latent自体**に向けるべきである（latentは全体の4〜10%）。また、offset（全体の20〜30%）とGaussスケール（約10%）にはprototypeを試していない。

## 方法（Stage A、学習なし）

- 対象：[E005](E005_encode_time_steps.md)と同じ4 run（latentが最終的に崩壊していないint版）。
- 残差：各streamの連続残差（量子化ステップ単位、丸めると符号化されたシンボルに一致）と、COSAが予測したscale index。latentは4チャネル、offsetはactive slotごとの3座標、Gaussスケールはanchorごとの3値。
- **prototype oracle（ReCo型、E002のReCo-Aと同じ方法）**：残差をk-meansでM個（16・64・256）にまとめ、平均シフトした残差を同じscale indexで符号化する。indexは (a) 要素ごと、(b) 8³ブロックごと、(c) 16³ブロックごとに割り当てる（ブロックごとの場合、そのブロックの符号長が最小のprototypeを選ぶ）。辞書（FP16）とindex（経験エントロピー）を課金した正味の削減を出す。encoder側のoracleなので上限の目安。
- **latentの2パス空間文脈（文脈型、実現可能な復号器）**：Morton順で偶数番目のanchorを先にCOSAのモデルで復号し、奇数番目のanchorのlatentを、近傍k個（1・4・8）の偶数anchorの復号済みlatentと標準化残差から線形予測する（平均のずらしとscaleの縮小）。奇数anchorの半分で学習し、残り半分で評価して奇数anchor全体へ換算する。縮小率は学習側だけで決め、予測器の重みはFP16で課金する。
- 出力：各streamの方法ごとの正味の削減（全体比%）。

## 仮説と判定基準（事前固定）

- streamごと（latent・offset・Gaussスケール）に、方法の中で最良の正味削減を取る。4 run中3 run以上で全体の1%以上なら、そのstreamを「ReCo-Rの候補」とする。
- **H8**：候補streamの最良削減の合計が、4 run中3 run以上で全体の5%以上。
- 判定：
  - H8成立 → 候補streamをまとめたReCo-Rの学習版をPhase 1RのPilotとして設計する。
  - H8不成立で候補streamがある → 候補として記録し、OrbitやSetの再定式化との組み合わせ（対象streamが重ならないもの）で5%に届くかを検討する。
  - 候補streamがない → ReCoの共有構造は、latentを含めても健全なモデルには余地がないと記録する。
- 1%と5%は研究計画 §4bの基準（組み合わせの各成分の下限と、Pilotへ進む上限の基準）。

## Stage B（実行前にここへ追記する）

ReCoが主張する高PSNR側（λ=0.001）の健全なモデル（E004 Stage 2の曲線）で、E002のPilot 0とStage Aを実行する。

## 結論（Stage A、2026-11-03 01:47）

- **判定：候補streamなし、H8不成立**。
- prototype oracleは、latent・offset・Gaussスケールのどのstreamでも、どのMとどの割当て（要素ごと・8³・16³ブロック）でも正味が負（−0.3〜−11.7%）。平均シフトで減る符号長より、indexと辞書のコストが大きい。latentの2パス空間文脈は +0.09〜+0.31% で、小さいがプラス。
- 解釈：COSAの文脈（幾何文脈＋latent）を条件にした後の残差には、特徴（E002）を含めてどのstreamにも、まとめて送れる共通構造（クラスタ）が残っていない。
- 否定されたこと：ReCoの「共通構造を一度送り、各anchorは差分だけ送る」を、残差の平均シフトとして使う形は、どのstreamでも健全なモデルに余地がない。
- 残ること：
  - (a) 提案が主張する高PSNR側（Stage B、E004 Stage 2の健全な曲線のλ=0.001で実行する）。
  - (b) 提案のStage B（繰り返す物体をinstanceとして送り、anchorと座標の数そのものを減らす）。これは残差の符号化の改善ではないので、ここのoracleでは上限が出ない。繰り返す物体のあるシーンが前提になる。
  - (c) latentの空間文脈（+0.3%まで）は、他の再定式化と組み合わせる小さな成分として記録する（1%の下限には届かない）。

## 結果

<!-- results:start -->
### Stage A 集計（`python -m gsclab.analysis.phase1r` が自動生成。値は全体ビットに対する正味の削減%）

| run | stream | 全体比 | prototype 要素ごと（M=16/64/256） | 8³ブロック | 16³ブロック | 2パス空間文脈（k=1/4/8） | 最良 | W&B |
|---|---|---|---|---|---|---|---|---|
| E001/deep_blending/drjohnson/int_lmb0.004 | anchor_latent | 4.2% | -2.12 / -3.53 / -5.23 | -1.00 / -1.69 / -2.24 | -0.38 / -0.71 / -1.11 | +0.09 / +0.13 / +0.13 | **+0.13** | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/j649vtrs) |
| E001/deep_blending/drjohnson/int_lmb0.004 | offset | 29.9% | -4.43 / -7.44 / -11.13 | -0.68 / -1.17 / -1.97 | -0.34 / -0.55 / -0.93 | — | **-0.34** | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/j649vtrs) |
| E001/deep_blending/drjohnson/int_lmb0.004 | gaussian_scaling | 10.2% | -1.92 / -3.15 / -4.68 | -0.87 / -1.52 / -2.39 | -0.32 / -0.60 / -1.05 | — | **-0.32** | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/j649vtrs) |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | anchor_latent | 9.5% | -1.88 / -3.05 / -4.47 | -1.07 / -1.88 / -2.90 | -0.56 / -0.96 / -1.55 | +0.23 / +0.31 / +0.31 | **+0.31** | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/22cosq54) |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | offset | 28.5% | -5.47 / -8.22 / -11.71 | -1.07 / -1.68 / -2.59 | -0.68 / -1.00 / -1.52 | — | **-0.68** | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/22cosq54) |
| E003/deep_blending/playroom/int_lmb0.004_qat5k | gaussian_scaling | 9.1% | -1.95 / -3.15 / -4.69 | -1.28 / -2.13 / -3.25 | -0.74 / -1.22 / -1.91 | — | **-0.74** | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/22cosq54) |
| E003/deep_blending/playroom/int_lmb0.004_seed1 | anchor_latent | 6.8% | -1.95 / -3.35 / -4.91 | -1.16 / -2.10 / -3.20 | -0.54 / -1.04 / -1.72 | +0.19 / +0.26 / +0.26 | **+0.26** | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/xbr5tl7c) |
| E003/deep_blending/playroom/int_lmb0.004_seed1 | offset | 28.9% | -4.57 / -7.72 / -11.55 | -0.82 / -1.50 / -2.55 | -0.46 / -0.84 / -1.44 | — | **-0.46** | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/xbr5tl7c) |
| E003/deep_blending/playroom/int_lmb0.004_seed1 | gaussian_scaling | 10.6% | -1.84 / -3.16 / -4.79 | -1.12 / -1.99 / -3.15 | -0.53 / -0.99 / -1.70 | — | **-0.53** | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/xbr5tl7c) |
| E001/mipnerf360/bicycle/int_lmb0.002 | anchor_latent | 4.0% | -2.06 / -3.41 / -5.03 | -1.71 / -2.79 / -3.31 | -1.35 / -2.23 / -2.79 | +0.05 / +0.08 / +0.09 | **+0.09** | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6xwvmyze) |
| E001/mipnerf360/bicycle/int_lmb0.002 | offset | 20.0% | -3.46 / -4.50 / -6.58 | -2.10 / -2.33 / -3.57 | -1.80 / -1.82 / -2.82 | — | **-1.80** | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6xwvmyze) |
| E001/mipnerf360/bicycle/int_lmb0.002 | gaussian_scaling | 10.0% | -1.78 / -2.95 / -4.40 | -1.43 / -2.43 / -3.70 | -1.07 / -1.84 / -2.86 | — | **-1.07** | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6xwvmyze) |

- 候補stream（1%以上が3/4 run以上）：なし
- 候補streamの合計：—
- H8（合計 ≥ 5% が3/4 run以上）：不成立
<!-- results:end -->
