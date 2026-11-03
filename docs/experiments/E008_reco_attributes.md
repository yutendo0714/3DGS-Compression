# E008：ReCo-R — latent・offset・Gaussスケールの共有構造（学習なし）

- 作成：2026-11-03 01:30（目的・仮説・判定基準は結果を見る前に固定） / 状態：Stage A 実行待ち（tmux `e008`、E006・E007の後）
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

## 結果

<!-- results:start -->
<!-- results:end -->
