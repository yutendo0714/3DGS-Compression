# E004：崩壊しないQAT — 学習スケジュールに依存しない対策と一般性

- 作成：2026-11-02 21:25（仮説・判定基準・選択規則は結果を見る前に固定） / 状態：Stage 1完了（H2支持、F2を選択）、Stage 2実行中（tmux `e004s2`）
- W&B：group `E004`
- 前提：[E003](E003_qat_latent_collapse.md)でH1を支持（QAT開始を5Kへ遅らせると崩壊せず、float版と同等のRD）。観測runで機構H1′（per-tensor活性量子化の連結入力で、∝ 1/scale に拡大する学習時latentが幾何文脈を潰す）を確認。
- 追記（2026-11-03、Stage 1の結果を見る前）：E003 `seed1`は途中で崩壊し16Kで回復した（最終latent 6.77%、`qat5k`比 +5.2%）。公式int設定のrunはこれまで全て2.5〜5K時点で崩壊状態にあり、最終的に崩壊が残るかは回復の時期による（E003の追記）。判定基準は変えない。

## 目的

1. 崩壊の原因（学習時に文脈へ渡る `latent + noise/scale` の値域爆発）を直接取り除く対策が、公式のQATスケジュールのままで崩壊を防ぐか。
2. 対策2種（スケジュール変更 F1／原因除去 F2）の優劣と、seedによるばらつき。
3. 公式int版に対する改善がシーン・レートを越えて成り立つか、崩壊しない設定で悪化しないか。

## 比較する系（int版はすべて公式設定・公式Scaffold初期値（E000）を共有）

| 記号 | 実装 | 変更点 |
|---|---|---|
| 公式int | `scaffold_codec_int.train`（E001、E003 `seed1`） | なし |
| F1 | `scaffold_codec_int.train` + `model.qat_start_iteration=5000` | fake-quantの開始を5Kへ（observerは0から）。E003 `qat5k`と同じ |
| F2 | `gsclab.models.cosa_int`（`xint`）+ `model.latent_context_rounding=true` | 学習時、latent entropy段とlatent文脈へ渡す値を復号器と同じ `mean + round(z)/s` にする（straight-through、[実装](../../src/gsclab/models/cosa_int.py)）。latentのレート項は公式の一様ノイズ代理のまま。QATスケジュールは公式（0から） |
| float | `scaffold_codec.train`（E001） | 参照（ビット一致なし） |

F2では`model.observer_log_every=100`でobserver値域も記録する（読み取りのみで学習は変わらない）。

## 仮説

- **H2（F2が崩壊を防ぐ）**：F2は公式スケジュールのままで崩壊しない（latent 4本のpayload ≥ 全体の0.5%）。かつ、1K iter以降に記録した全時点で、幾何文脈が使えるint8段数（幾何文脈の最大値 ÷ 入力int8ステップ）が `anchor_latent_entropy.1.0` と `anchor_latent_fusion.0` の入力でともに8段以上を保つ（公式int版の観測runでは1K以降1段未満）。
- **H3（一般性）**：Stage 2で選んだ対策は、公式int版に対してシーン別BD-rateで改善し、崩壊しない設定では悪化しない。

## 段階と判定基準（事前固定）

### Stage 1：playroom λ=0.004（tmux `e004`）

runs：`xint_lmb0.004_round_seed0`、`xint_lmb0.004_round_seed1`、`int_lmb0.004_qat5k_seed1`（F1 seed 0はE003 `qat5k`、公式int seed 1はE003 `seed1`を使う）。

- H2：F2の2 seedがともに上記2条件を満たせば支持。どちらかが崩壊すれば棄却。
- 各runはfloat run（E001）に対する生のサイズ比、ΔPSNR（29視点の対応差の平均±標準誤差）、同PSNR換算サイズ比（E003と同じ傾き換算）で記録する。
- **Stage 2で使う対策の選択規則**：F1・F2それぞれ2 seedの同PSNR換算サイズ比（float比）の平均を比べ、小さい方を選ぶ。差が2%以内ならF2（スケジュールに依存しないため）。H2が棄却された場合はF1。

### Stage 2：deep_blending 2シーンのRD曲線

- 選んだ対策で playroom・drjohnson の残り4点（λ = 0.001, 0.002, 0.008, 0.016）を学習し、λ=0.004（Stage 1／E004 drjohnson追加run）と合わせて5点の曲線にする。公式int版の5点はE001（Phase B）。
- 投入：`scripts/train/queue_E004_stage2.sh F1|F2`（引数はStage 1の選択規則の結果。λ=0.004のplayroomはStage 1のseed 0 run）。
- **H3の判定**：シーン別BD-rate（対策 vs 公式int、PCHIP、共通PSNR区間）について
  - 2シーンの平均が −5%以下 → 「一般的な改善」として採用（研究計画のGo基準と同じ −5%）。
  - −5%より大きいが、公式int版が崩壊した点で生のサイズが5%以上小さく（ΔPSNR ≥ −0.05 dB）、崩壊しなかった点で生のサイズ比 ≤ 1.02 かつ ΔPSNR ≥ −0.05 dB → 「崩壊時だけ効く頑健化」として記録（一般的な改善とは主張しない）。
  - いずれかのシーンでBD-rate > +2% → 悪化ありとして原因を調べる。
  - 追記（2026-11-03、Stage 2のデータが出る前）：公式int版に最終崩壊の点が1つも無い場合、2つ目の区分（頑健化）は「該当なし」とする。
- 公式int版の各点で崩壊（latent < 0.5%）の有無を記録し、崩壊の頻度（λ依存性）を報告する。
  - 追記（2026-11-03、Stage 2開始前）：一時崩壊（5K時点のlatent coding scale < 0.01で後に回復）と回復iterも記録する（定義はE003の追記。記述のみで、H3の判定には使わない）。
- 参考として、論文のfloat曲線に対するBD-rateも併記する（本環境のfloat 5点は未学習のため）。

### Stage 3（Stage 2の結果を見て設計し、ここに追記してから実行）

Mip-NeRF 360（bicycle, garden, room）への展開。

## Stage 1の結論（2026-11-03 09:05）

- **判定：H2を支持**。F2（復号器と同じ丸めlatentを文脈へ渡す）は、公式のQATスケジュールのまま2 seedとも崩壊しなかった（latent 9.75%・9.28%）。1K iter以降の幾何文脈の最少段数は44.8段・61.0段（基準8段、公式int版の観測runは1段未満）。latent coding scaleは5K時点で0.86（公式int版は6.4e-6〜1.6e-4）で、崩壊の谷そのものが起きない。
- **選択規則：F2**（同PSNR換算サイズ比のfloat比、2 seed平均：F1 1.037、F2 0.882）。F1 seed 1はPSNRが低く（30.798 dB、float比 −0.104 ± 0.075 dB）、傾き換算で大きく出ている。生のサイズはF1・F2とも float比1.00〜1.01。
- 公式int版との比較（参考）：F2の2 seedは、崩壊した公式int seed 0（1,567,792 B、30.907 dB）よりPSNRが+0.06〜+0.08 dB高く、サイズが13.2%・13.7%小さい。一時崩壊の公式int seed 1（1,441,760 B、30.989 dB）とは、ほぼ同じPSNRで5.6%・6.2%小さい。
- Stage 2は事前の選択規則どおりF2で実行する。

## 結果

<!-- results:start -->
### Stage 1 集計（`python -m gsclab.analysis.latent_collapse` が自動生成）

**deep_blending/playroom、λ=0.004**

| run | latent B（全体比） | 崩壊 | 特徴 B | 全体 B | anchors | PSNR | ΔPSNR vs float（29視点の対応差 ± SE） | サイズ比 vs float（生） | 同PSNR換算 | latent coding scale 5K / 30K | 幾何文脈の最少段数（1K以降） | W&B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| float（E001、参照） | 137,390（10.17%） | no | 390,054 | 1,351,557 | 87,777 | 30.902 | — | 1.000 | 1.000 | 0.54 / 1.15 | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/aqo0xn1i) |
| 公式int seed 0（E001） | 144（0.01%） | yes | 740,819 | 1,567,792 | 81,074 | 30.907 | +0.004 ± 0.043 | 1.160 | 1.151 | 6.4e-06 / 0.02 | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/02tcewdz) |
| 公式int seed 1（E003） | 97,646（6.77%） | no（一時：16Kで回復） | 461,339 | 1,441,760 | 94,464 | 30.989 | +0.087 ± 0.077 | 1.067 | 0.913 | 0.00016 / 0.41 | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/i85sfyvf) |
| F1 seed 0（E003 qat5k） | 130,200（9.50%） | no | 429,600 | 1,370,704 | 86,968 | 30.990 | +0.088 ± 0.053 | 1.014 | 0.866 | 0.56 / 0.83 | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/l38239ws) |
| F1 seed 1 | 136,472（10.09%） | no | 401,498 | 1,352,587 | 86,543 | 30.798 | -0.104 ± 0.075 | 1.001 | 1.207 | 0.98 / 1.19 | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7vyhfem3) |
| F2 seed 0 | 132,636（9.75%） | no | 414,152 | 1,360,389 | 84,685 | 30.963 | +0.061 ± 0.078 | 1.007 | 0.903 | 0.86 / 1.13 | 44.8 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qfwz6a5m) |
| F2 seed 1 | 125,563（9.28%） | no | 403,969 | 1,352,492 | 85,213 | 30.985 | +0.083 ± 0.092 | 1.001 | 0.862 | 0.86 / 1.26 | 61.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/f17l5wis) |

同PSNR換算の傾き k = d ln(サイズ)/d PSNR = 1.79 /dB（論文float曲線、PCHIP、float runのPSNRで評価）

- H2（F2の2 seedが崩壊せず、幾何文脈の段数 ≥ 8）：支持
- 同PSNR換算サイズ比（float比、2 seed平均）：F1 1.037、F2 0.882
- 選択規則によるStage 2の対策：**F2**

### Stage 2 集計（対策 F2 vs 公式int、deep_blending）

| scene | λ | 公式int PSNR / B（latent、崩壊） | 対策 PSNR / B（latent、崩壊） | サイズ比（対策/公式） | ΔPSNR（対応差 ± SE） | W&B（公式 / 対策） |
|---|---|---|---|---|---|---|
| playroom | 0.001 | （未完了） | （未完了） |  |  |  /  |
| playroom | 0.002 | （未完了） | （未完了） |  |  |  /  |
| playroom | 0.004 | 30.907 / 1,567,792（0.01%、最終） | 30.963 / 1,360,389（9.75%、なし） | 0.868 | +0.056 ± 0.062 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/02tcewdz) / [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qfwz6a5m) |
| playroom | 0.008 | （未完了） | （未完了） |  |  |  /  |
| playroom | 0.016 | （未完了） | （未完了） |  |  |  /  |
| drjohnson | 0.001 | （未完了） | （未完了） |  |  |  /  |
| drjohnson | 0.002 | （未完了） | （未完了） |  |  |  /  |
| drjohnson | 0.004 | 29.553 / 1,750,595（4.16%、一時：17Kで回復） | （未完了） |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qou1p5lb) /  |
| drjohnson | 0.008 | （未完了） | （未完了） |  |  |  /  |
| drjohnson | 0.016 | （未完了） | （未完了） |  |  |  /  |

| scene | 点数（公式 / 対策） | BD-rate 対策 vs 公式int | BD-rate 対策 vs 論文float（参考） | BD-rate 公式int vs 論文float（参考） |
|---|---|---|---|---|
| playroom | 1 / 1 | — | — | — |
| drjohnson | 1 / 0 | — | — | — |

- H3の判定：両シーンの5点が揃ってから（事前規則）

<!-- results:end -->
