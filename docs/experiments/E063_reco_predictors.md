# E063：ReCo-Pの予測器を豊かにする（探り → 本番）。近くのanchor、位置、小さなMLP、感度の推定、α

- 作成：2026-12-07 04:51 / 状態：完了（H63不成立、12-07 06:18）
- 位置付け：
  - [E060](E060_reco_posthoc.md)の事前の分岐の、ReCoの次の形の候補の1つ目（予測器を豊かにする形）。2つ目（ステップに合わせて学習を続ける形）は、学習を変えるので、Aの後の18点で分けられる約0.03 dBより小さい得は見えにくい。3つ目のRDOQ（[E061](E061_rdoq.md)）は、探りで損だった。
  - ReCo-Pのheadは、同じビットで+0.019 dBを取った。理想w(0.5)（真の感度、平均+0.042 dB）の約45%で、差の約+0.02 dBが、予測を良くして取りうる幅である（理想はテスト視点での上限ではない）。
  - 本番は、[E062](E062_stack.md)の容器（学習を変えない符号化の4つ、ReCo-P/s）の上で、ReCo-P/sを置き換える形で比べる。

## 探りの方法（[`gsclab.probes.reco_predictors`](../../src/gsclab/probes/reco_predictors.py)、容器は作らない）

- 対象：[E053](E053_anneal_all_arms.md)のO3 ＋ Aのseed 0の9本（E061の探りと同じ。本番の18本とは別のモデル）。
- 共通：E060と同じ感度（訓練視点の4枚に1枚、Gauss–Newtonの対角）、ℓ = clamp(α/2 (ŷ − m), ±2) + β、βは3つのstreamのビットが学習済みの点と同じになるように解く。特徴の行は、activeなoffsetの数を読まない（E062の容器で使えるため）。
- 予測器（どれも、復号器が属性の前に持つ量だけを読む）：
  - **P0**：E062と同じ（ridge、[x, x²]、xは文脈c・位置のスケール・activeなoffsetの数）。比べる基準。
  - **P1**：P0に、格子で隣り合う26方向のanchorの、xの平均と、隣の数を足す（ridge）。
  - **P2**：P0に、anchorの位置（正規化した座標3つ、その2乗3つ、積3つ）を足す（ridge）。
  - **P3**：xから、隠れ層16の小さなMLP（GELU）で3つのstreamを同時に予測する（Adam、1,000回、乱数のseed 0、重み減衰1e-4）。
  - **P4**：P1の入力に、P3のMLP。
  - **P5**：P0を、訓練視点のすべてで求めた感度に合わせる（符号器の時間が約4倍になる）。
  - **αの違い**：P0で、α = 0.75と1.0。
- 送るheadのバイトの違いは、同じモデルの一様な曲線の傾きでPSNRに換算して引く（P0の424 Bに対する増分）。

## 探りから本番への規則（探りの前に固定）

- 9本での、P0に対する正味の差（同じビットでのPSNRの差 − headの増分の換算）の平均が最大の形を選ぶ。
- その平均が+0.004 dB未満なら、本番は回さず、「試した形では、予測器を豊かにしても得はほとんど増えない」と記録する。
- 本番は、E062の18本で、選んだ形を容器にしてE062のstackと比べる。判定の基準（E060と同じ形）は、本番の前にこのノートに書く。

## 探りの結果（12-07 05:01〜05:21。W&Bは`outputs/E063/explore/summary.json`の`wandb`）

- 9本の平均（P0に対する正味の差、正の本数）：

  | 形 | 正味の差 | 正の本数 | 同じビットでのO3に対する差 |
  |---|---|---|---|
  | P0 | 0 | — | +0.0113 dB |
  | P1（近くのanchor、ridge） | −0.0007 dB | 4/9 | +0.0108 dB |
  | P2（位置、ridge） | −0.0007 dB | 5/9 | +0.0106 dB |
  | P3（streamごとのMLP、x） | +0.0080 dB | 8/9 | +0.0207 dB |
  | **P4（streamごとのMLP、x ＋ 近くのanchor）** | **+0.0083 dB** | 7/9 | +0.0228 dB |
  | P5（全視点の感度） | +0.0001 dB | 4/9 | +0.0114 dB |
  | P0、α 0.75 | −0.0002 dB | 6/9 | +0.0110 dB |
  | P0、α 1.0 | −0.0049 dB | 3/9 | +0.0064 dB |

- 規則（探りの前に固定）により、正味の差の平均が最大の**P4**を選んだ。+0.004 dBを超えたので、本番を回す。P3との差は+0.0003 dBと小さいが、規則どおりP4にする。
- 読み（記述）：線形の予測に、近くのanchorや位置を足しても、ほとんど変わらない。非線形（小さなMLP）にすると、同じビットでの得がほぼ倍になる。感度の推定を全視点にしても、αを変えても、良くならない。

## 本番の判定基準（事前固定。2026-12-07 05:23、本番の実装と実行の前）

- 本番の形：E062の容器（`gsclab.models.cosa_stack`）で、ReCo-P/sのhead（P0）を、P4のhead（streamごとのMLP、隠れ層16、GELU、入力は標準化したx、その近くのanchorの平均、隣の数。特徴のMLPは、maskに依る入力（activeなoffsetの数と、その近くの平均）を読まない）に置き換える。
  - MLPは、探りと同じ手順で合わせる（ln wへのMSE、Adam 1,000回、乱数のseed 0、重み減衰1e-4）。α = 0.5、R = 2、βは3つのstreamのビットが学習済みの点（E059のLで動かした後）を超えない最大の値。
  - headの数はfp16で送る（約2,700個、約5.3 KB）。
- 対象：E062と同じ18本（E023・E039のO3、30,000回、E059のLで動かす）。比べる相手は、E062の容器（P0のstack）。
- **H63**：P4のstack vs P0のstackで、次をすべて満たす。
  - 18点の同じサイズでの対応のある差（kは、P0のstackの、同じシーン・seedの曲線のその点の傾き）が、平均 > 2 SE、かつ、どの1点を除いても平均 > 0。seed 1の9点だけでも、同じ条件を満たす。
  - 3シーン × 2 seedの平均の曲線どうしで、PSNRのBD-rate ≤ −0.5%、SSIM・LPIPSのBD-rate ≤ 0。
  - 全runで、復号の確認（E062と同じ項目）が通る。
- 予想：同じサイズで+0.005〜+0.01 dB（探りの正味の差は+0.0083 dB。探りはAの段の後のモデルで、本番は30,000回のモデル）。
- その後の分岐（事前に固定）：
  - 成立 → 学習を変えない符号化の容器のheadを、P4にする（`cosa_stack`の標準）。
  - 不成立 → P0のままにする。どこで失ったか（同じビットでの得、headのバイト、R²）を記述で分けて記録する。

## 実行

- 探り：tmux `e063x`、[`scripts/analysis/probe_E063x.sh`](../../scripts/analysis/probe_E063x.sh)（GPUの予算に4.5 GBの空きを確かめてから、`gsclab.capped`で上限をつけ、4スレッド）。W&Bにまとめのanalysisのrunを1つ。
- 本番の実装（12-07 05:3x、判定基準の後）：
  - [`gsclab.models.cosa_reco_posthoc`](../../src/gsclab/models/cosa_reco_posthoc.py)にMLPのhead（`reco_step_head = "mlp"`、`reco_step_neighbours`）を足した。線形のheadのパラメータの順（E060・E062の容器の並び）は変えていない。
  - [`gsclab.stack_recode`](../../src/gsclab/stack_recode.py) `--head p4`：E062と同じ手順で、headだけをP4にする。MLPの当てはめは、探りと同じ関数（`gsclab.reco_recode.train_mlp`）。
  - テスト：MLPのheadが0ならO3と同じ（headの分を除く）。組み立てた容器で、maskの3つの形のどれでも、復号器が符号器と同じ倍率をbit単位で導く。特徴のMLPがmaskに依る入力を読むと、復号で止まる。
- 本番：tmux `e063p`、[`scripts/analysis/probe_E063.sh`](../../scripts/analysis/probe_E063.sh)（4.5 GB、4スレッド）。

## 経過

- 12-07 05:29〜06:16、本番の18本（tmux `e063p`、1本約2.6分）。全runで確認が通った。

## 結論（2026-12-07 06:18）

- **判定：H63不成立**（事前の規則）。P4のstack vs P0のstack（E062）：
  - 同じサイズでの差は、18点で+0.0052 ± 0.0027 dB（12/18が正、drop-oneの最小 +0.0035）。平均がSEの2倍にわずかに届かない。seed 1の9点では+0.0019 ± 0.0026 dB。
  - 平均の曲線のBD-rateは、PSNR −0.38%（基準は−0.5%以下）、SSIM +0.06%、LPIPS +0.17%。
- 事前の分岐（不成立）：容器のheadはP0のままにする。どこで失ったかを、記述で分ける。
  - 同じビットでの得：P4は+0.0283 dB、同じ処理の中のP0は+0.0193 dBで、P4のほうが+0.0090 dB多い（探りの+0.0115 dBと同じくらい）。予測のR²（全anchor）は、offset 0.42、Gaussのスケール 0.38、特徴 0.54。
  - headのバイト：P4は平均5,396 B（P0は424 B）。λごとに見ると：

    | λ | 同じビットでのP0に対する得 | サイズの増加 | 同じサイズでの差 |
    |---|---|---|---|
    | 0.0006 | +0.0136 dB | +0.09% | +0.0127 dB |
    | 0.002 | +0.0100 dB | +0.18% | +0.0078 dB |
    | 0.008 | +0.0035 dB | +0.52% | −0.0048 dB |

  - 予測は良くなったが、約5 KBのheadの費用が、低いレートの小さなファイル（約1 MB）で得を上回った。高いレートの2つのλだけなら、得は残る。
  - 探り（Aの段の後のモデル）の正味の差は+0.0083 dBで、本番の+0.0052 dBより大きかった。探りでも、λ0.008の3本は、headの費用を引くと−0.0046、−0.0017、+0.0009 dBで、ほぼ0か負だった。探りの平均を押し上げたのは、ほかのλ（とくにbonsaiの2本）である。（12-07 06:20に直した。最初は「λ0.008の3本は正だった」と誤って書いた）
- 次の形の候補（記録。回すかは別に決める）：headを小さくする形（隠れ層を減らす、streamの間で最初の層を共有する、重みを8ビットにする）。小さなファイルでの費用が下がれば、同じビットでの得（+0.009 dB）の多くが残る見込みである。


## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.reco_predictors` が自動生成）

runの数：18/18

| シーン | λ | seed | P0のstack（E062）：PSNR / B | P4のstack：PSNR / B（サイズの差） | PSNRの差 | head B | 同じビット：P4 / P0（どちらも学習済みの点に対して） | 確認 | W&B |
|---|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 0 | 29.840 / 5,445,498 | 29.845 / 5,450,484（+0.092%） | +0.0052 | 5,396 | +0.0104 / +0.0049 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/p7huamiq) |
| counter | 0.002 | 0 | 29.429 / 3,019,934 | 29.436 / 3,024,906（+0.165%） | +0.0069 | 5,396 | +0.0230 / +0.0158 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/15uhotf8) |
| counter | 0.008 | 0 | 27.782 / 1,054,898 | 27.793 / 1,059,877（+0.472%） | +0.0115 | 5,396 | +0.0264 / +0.0150 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/w5r0m7pk) |
| kitchen | 0.0006 | 0 | 31.804 / 5,866,192 | 31.816 / 5,871,162（+0.085%） | +0.0122 | 5,396 | +0.0277 / +0.0158 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/djqt3r4g) |
| kitchen | 0.002 | 0 | 31.199 / 2,873,991 | 31.213 / 2,878,960（+0.173%） | +0.0135 | 5,396 | +0.0275 / +0.0145 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0j65hc8k) |
| kitchen | 0.008 | 0 | 29.387 / 939,536 | 29.388 / 944,502（+0.529%） | +0.0012 | 5,396 | +0.0135 / +0.0114 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/s76kthuw) |
| bonsai | 0.0006 | 0 | 33.021 / 4,722,574 | 33.057 / 4,727,474（+0.104%） | +0.0356 | 5,396 | +0.0321 / -0.0031 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ul2ulug6) |
| bonsai | 0.002 | 0 | 32.368 / 2,420,241 | 32.394 / 2,425,195（+0.205%） | +0.0261 | 5,396 | +0.0506 / +0.0250 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/g3nw1pw0) |
| bonsai | 0.008 | 0 | 30.475 / 913,483 | 30.476 / 918,428（+0.541%） | +0.0004 | 5,396 | +0.0627 / +0.0612 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/in7efck1) |
| counter | 0.0006 | 1 | 29.872 / 5,444,780 | 29.873 / 5,449,757（+0.091%） | +0.0012 | 5,396 | +0.0142 / +0.0128 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ki7pss8d) |
| counter | 0.002 | 1 | 29.503 / 2,989,624 | 29.511 / 2,994,601（+0.166%） | +0.0073 | 5,396 | +0.0289 / +0.0219 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7plt97bu) |
| counter | 0.008 | 1 | 28.361 / 1,033,826 | 28.366 / 1,038,793（+0.480%） | +0.0049 | 5,396 | +0.0057 / +0.0015 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5ixht7lm) |
| kitchen | 0.0006 | 1 | 31.664 / 5,872,773 | 31.677 / 5,877,726（+0.084%） | +0.0138 | 5,396 | +0.0247 / +0.0100 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ytbiqpea) |
| kitchen | 0.002 | 1 | 31.048 / 2,874,781 | 31.053 / 2,879,752（+0.173%） | +0.0052 | 5,396 | +0.0380 / +0.0329 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sik3krle) |
| kitchen | 0.008 | 1 | 29.449 / 920,595 | 29.454 / 925,568（+0.540%） | +0.0048 | 5,396 | +0.0284 / +0.0241 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/df9p76ax) |
| bonsai | 0.0006 | 1 | 33.057 / 4,723,839 | 33.070 / 4,728,813（+0.105%） | +0.0128 | 5,396 | +0.0298 / +0.0171 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/v9w9wg57) |
| bonsai | 0.002 | 1 | 32.339 / 2,412,469 | 32.340 / 2,417,498（+0.208%） | +0.0014 | 5,396 | +0.0505 / +0.0487 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/62yq6i3w) |
| bonsai | 0.008 | 1 | 30.554 / 926,922 | 30.551 / 931,902（+0.537%） | -0.0023 | 5,396 | +0.0156 / +0.0176 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4o0xc1ws) |

- **H63：不成立**（同じサイズでの差：18点 +0.0052 ± 0.0027 dB（12/18が正、drop-oneの最小 +0.0035）、seed 1の9点 +0.0019 ± 0.0026 dB（drop-oneの最小 +0.0006）。平均の曲線のBD-rate：PSNR -0.38%、SSIM +0.06%、LPIPS +0.17%。BD-PSNR +0.0050 dB。基準：PSNRのBD-rate ≤ -0.5%、SSIM・LPIPS ≤ 0、雑音を見る条件、全runの確認）
- 記述（18本）：同じビットでの差の平均は、P4 +0.0283 dB、P0（同じ処理の中で）+0.0193 dB、理想w(0.5) +0.0411 dB。headのバイトの平均 5,396 B（P0は424 B）。SSIMの差の平均 +0.00004、LPIPSの差の平均 -0.00005
<!-- results:end -->
