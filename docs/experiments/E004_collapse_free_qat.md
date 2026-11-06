# E004：崩壊しないQAT — 学習スケジュールに依存しない対策と一般性

- 作成：2026-11-02 21:25（仮説・判定基準・選択規則は結果を見る前に固定） / 状態：Stage 1完了（H2支持、F2を選択）、Stage 2完了（H3支持：一般的な改善、平均BD-rate −19.6%）、Stage 3は一時停止（2026-11-06 02:15、結果が出る前）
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

### Stage 3：Mip-NeRF 360 3シーンのRD曲線（2026-11-06 01:54追記。Stage 3のrunはまだ1本も学習していない）

- 動機（Stage 2の結果から）：deep_blendingでは公式int版の10点すべてが5K時点で崩壊状態にあり（latent coding scale < 0.001）、最終崩壊は2点だった。Mip-NeRF 360の公式int版（bicycle・garden・roomの15点、E001）も全点が5K時点で崩壊状態だが、10〜20.5Kで全点回復しており、最終崩壊は0点。Stage 3は「最終崩壊の無いシーン群でもF2が改善するか、少なくとも悪化しないか」を調べる。
- runs：F2（Stage 2と同じ設定：`xint` + `model.latent_context_rounding=true model.observer_log_every=100`、seed 0）で、bicycle・garden・room × λ = 0.0006, 0.001, 0.002, 0.004, 0.008 の15 run。公式int版の5点はE001（Phase A/B、全て完了済み）。
- **H3b（Mip-NeRF 360での一般性）**：シーン別BD-rate（F2 vs 公式int、PSNR、PCHIP、共通区間）の3シーン平均について
  - ≤ −5% → 「Mip-NeRF 360でも一般的な改善」。F2を以後のint版の基準（ベースライン）とする。
  - −5%より大きく、全シーンで ≤ +2% → 「改善は小さいが悪化しない」と記録する（F2を基準にするかは別途判断）。
  - いずれかのシーンで > +2% → 悪化ありとして原因を調べる。
- 記述のみ（判定に使わない）：SSIM・LPIPSのBD-rate、論文QAT曲線・論文float曲線に対するBD-rate、各点のサイズ比と公式int版の回復iter・latent比率の関係。
- 投入：`scripts/train/queue_E004_stage3.sh`（tmux `e004s3`）。λごとに3シーンずつ（0.002 → 0.0006 → 0.008 → 0.001 → 0.004）。Phase C（tmux `baselines`）と並行。
- 追記（Stage 2の結果を見た後）：Stage 2の表に「SSIM・LPIPSのBD-rate」と「論文QAT曲線に対するBD-rate」を参考列として追加した。H3の判定には使わない。
- **一時停止（2026-11-06 02:15）**：研究の優先を3案（Orbit・ReCo・Set）の改善に置くため、GPUを3案の実験へ回す。最初のrun（bicycle λ=0.002）を1.3K iterで止めた（W&B `tc14uu6s` は中断run、出力は未完了のまま残す）。完了した点は無く、結果は見ていない。再開するときは、この事前登録のまま同じスクリプトで実行する（完了済みのrunは飛ばされる）。F2は、3案をint版へ移植する段階（研究計画のPhase 2）で、崩壊の無い比較の土台として使う。

## Stage 1の結論（2026-11-03 09:05）

- **判定：H2を支持**。F2（復号器と同じ丸めlatentを文脈へ渡す）は、公式のQATスケジュールのまま2 seedとも崩壊しなかった（latent 9.75%・9.28%）。1K iter以降の幾何文脈の最少段数は44.8段・61.0段（基準8段、公式int版の観測runは1段未満）。latent coding scaleは5K時点で0.86（公式int版は6.4e-6〜1.6e-4）で、崩壊の谷そのものが起きない。
- **選択規則：F2**（同PSNR換算サイズ比のfloat比、2 seed平均：F1 1.037、F2 0.882）。F1 seed 1はPSNRが低く（30.798 dB、float比 −0.104 ± 0.075 dB）、傾き換算で大きく出ている。生のサイズはF1・F2とも float比1.00〜1.01。
- 公式int版との比較（参考）：F2の2 seedは、崩壊した公式int seed 0（1,567,792 B、30.907 dB）よりPSNRが+0.06〜+0.08 dB高く、サイズが13.2%・13.7%小さい。一時崩壊の公式int seed 1（1,441,760 B、30.989 dB）とは、ほぼ同じPSNRで5.6%・6.2%小さい。
- Stage 2は事前の選択規則どおりF2で実行する。

## Stage 2の結論（2026-11-06 01:54）

- **判定：H3を支持（一般的な改善）**。F2の公式int版に対するシーン別BD-rateは、playroom −24.50%、drjohnson −14.61%（平均 −19.55%、基準 −5%）。+2%を超えて悪化したシーンは無い。
- 10点すべてで、F2の生のサイズは公式int版より小さい（0.79〜0.99倍）。ΔPSNRは8点で正、2点で負（−0.012 ± 0.075 dB、−0.022 ± 0.056 dB。どちらも標準誤差の範囲内）。
- 公式int版は10点すべてが5K時点で崩壊状態にあった（latent coding scale < 0.001。F2は0.67〜0.90）。最終崩壊はplayroomのλ=0.004・0.008の2点だけ。一時崩壊だけの8点でも、F2の生のサイズは0.85〜0.99倍で、低レート（λが大きい）ほど差が大きい（λ=0.016で0.85倍・0.88倍）。崩壊の谷を通るだけで、回復した後もレートの損が残る。
- 参考（判定には使わない）：
  - F2の論文QAT曲線（論文が公表したint版の値）に対するBD-rateは、playroom −10.8%、drjohnson −1.1%。
  - F2の論文float曲線に対するBD-rateは −0.1%・+9.2%。論文のQAT曲線自体は、論文float曲線に対して +11.3%・+6.7%。
  - 本環境の公式int版は、論文QAT曲線に対して +17.0%・+14.4%（E001）。
- 解釈：公式のQATスケジュールでは、学習時に文脈へ渡す `latent + noise/scale` の値域が崩壊の谷で爆発し、学習初期にlatent文脈が失われる（E003・E004 Stage 1の機構）。これは観測した全runで起きている。F2は復号器と同じ丸めlatentを文脈へ渡すことで谷そのものを消し、deep_blendingではint版のレートをfloat版にほぼ揃える。論文のQAT曲線がfloat曲線より7〜11%大きいことも、同じ谷で説明できる可能性がある。ただし論文のrunのログは無いので、未確認。
- 次：Stage 3（Mip-NeRF 360、上記に事前登録）。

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
| playroom | 0.001 | 31.121 / 3,063,987（3.88%、一時：16.5Kで回復） | 31.236 / 2,981,148（5.90%、なし） | 0.973 | +0.115 ± 0.061 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/54eq1lrr) / [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/f9zh2cjf) |
| playroom | 0.002 | 31.194 / 2,110,357（5.18%、一時：12Kで回復） | 31.201 / 2,049,944（8.17%、なし） | 0.971 | +0.007 ± 0.051 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tmw4ssyi) / [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/amdtxnxx) |
| playroom | 0.004 | 30.907 / 1,567,792（0.01%、最終） | 30.963 / 1,360,389（9.75%、なし） | 0.868 | +0.056 ± 0.062 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/02tcewdz) / [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qfwz6a5m) |
| playroom | 0.008 | 30.589 / 1,082,175（0.01%、最終） | 30.577 / 854,265（12.62%、なし） | 0.789 | -0.012 ± 0.075 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4u4uorj4) / [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/837z9fzm) |
| playroom | 0.016 | 29.982 / 612,633（8.17%、一時：20Kで回復） | 30.125 / 538,463（13.21%、なし） | 0.879 | +0.143 ± 0.075 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9g2s79ys) / [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pb9bxv2c) |
| drjohnson | 0.001 | 29.936 / 3,715,612（3.29%、一時：17Kで回復） | 29.992 / 3,671,277（5.86%、なし） | 0.988 | +0.056 ± 0.036 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pe5i8nnf) / [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6q0uzijb) |
| drjohnson | 0.002 | 29.835 / 2,653,821（3.76%、一時：19Kで回復） | 29.812 / 2,598,511（7.57%、なし） | 0.979 | -0.022 ± 0.056 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qgd834ng) / [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/evm6wmna) |
| drjohnson | 0.004 | 29.553 / 1,750,595（4.16%、一時：17Kで回復） | 29.562 / 1,674,219（9.47%、なし） | 0.956 | +0.009 ± 0.079 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qou1p5lb) / [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/12wwsg16) |
| drjohnson | 0.008 | 29.210 / 1,141,073（3.57%、一時：19.5Kで回復） | 29.339 / 1,042,049（12.07%、なし） | 0.913 | +0.129 ± 0.042 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pn2el418) / [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q7sac3qx) |
| drjohnson | 0.016 | 28.695 / 761,942（7.61%、一時：15.5Kで回復） | 28.790 / 648,849（11.89%、なし） | 0.852 | +0.094 ± 0.058 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fkkf00sh) / [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/esm8wrhj) |

| scene | 点数（公式 / 対策） | BD-rate 対策 vs 公式int | SSIM・LPIPSのBD-rate 対策 vs 公式int（記述） | BD-rate 対策 vs 論文QAT（参考） | BD-rate 対策 vs 論文float（参考） | BD-rate 公式int vs 論文float（参考） |
|---|---|---|---|---|---|---|
| playroom | 5 / 5 | -24.50% | -15.81% ・ -13.18% | -10.80% | -0.10% | +33.61% |
| drjohnson | 5 / 5 | -14.61% | -2.33% ・ -3.88% | -1.06% | +9.22% | +26.89% |

- 2シーン平均のBD-rate（対策 vs 公式int）：-19.55%
- H3（事前規則）：**一般的な改善**（平均 ≤ −5%）
- 公式int版の最終崩壊：2/10点

### Stage 3 集計（対策 F2 vs 公式int、Mip-NeRF 360）

| scene | λ | 公式int PSNR / B（latent、崩壊） | 対策 PSNR / B（latent、崩壊） | サイズ比（対策/公式） | ΔPSNR（対応差 ± SE） | W&B（公式 / 対策） |
|---|---|---|---|---|---|---|
| bicycle | 0.0006 | 25.044 / 11,120,570（2.07%、一時：14.5Kで回復） | （未完了） |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/xcx54ify) /  |
| bicycle | 0.001 | 25.099 / 7,491,941（3.22%、一時：11.5Kで回復） | （未完了） |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/91v8if1h) /  |
| bicycle | 0.002 | 24.733 / 4,150,854（3.95%、一時：12Kで回復） | （未完了） |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tnsvg1g4) /  |
| bicycle | 0.004 | 24.368 / 2,274,473（5.94%、一時：12Kで回復） | （未完了） |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rzz0eala) /  |
| bicycle | 0.008 | 24.187 / 1,799,585（10.05%、一時：12.5Kで回復） | （未完了） |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lf0rsmps) /  |
| garden | 0.0006 | 27.281 / 11,932,840（1.48%、一時：16Kで回復） | （未完了） |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3phu7gza) /  |
| garden | 0.001 | 27.017 / 8,516,790（1.96%、一時：12.5Kで回復） | （未完了） |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q3aont9o) /  |
| garden | 0.002 | 26.306 / 4,632,598（2.52%、一時：16Kで回復） | （未完了） |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ziqgnmb7) /  |
| garden | 0.004 | 25.603 / 2,472,074（4.87%、一時：11.5Kで回復） | （未完了） |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/c5uhwqki) /  |
| garden | 0.008 | 25.241 / 1,563,343（5.68%、一時：12.5Kで回復） | （未完了） |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/jxfx0wuu) /  |
| room | 0.0006 | 32.131 / 4,185,071（2.42%、一時：13.5Kで回復） | （未完了） |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/63dya36o) /  |
| room | 0.001 | 32.019 / 3,323,467（2.29%、一時：20.5Kで回復） | （未完了） |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/r8yco9sj) /  |
| room | 0.002 | 31.835 / 2,180,652（3.27%、一時：19Kで回復） | （未完了） |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2n8vn33e) /  |
| room | 0.004 | 31.302 / 1,269,576（5.30%、一時：14.5Kで回復） | （未完了） |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gu2gcxy2) /  |
| room | 0.008 | 30.753 / 784,867（3.35%、一時：15Kで回復） | （未完了） |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4e99mboz) /  |

| scene | 点数（公式 / 対策） | BD-rate 対策 vs 公式int | SSIM・LPIPSのBD-rate 対策 vs 公式int（記述） | BD-rate 対策 vs 論文QAT（参考） | BD-rate 対策 vs 論文float（参考） | BD-rate 公式int vs 論文float（参考） |
|---|---|---|---|---|---|---|
| bicycle | 5 / 0 | — | — ・ — | — | — | +13.00% |
| garden | 5 / 0 | — | — ・ — | — | — | +4.62% |
| room | 5 / 0 | — | — ・ — | — | — | +23.26% |

- H3bの判定：3シーンの5点が揃ってから（事前規則）

<!-- results:end -->
