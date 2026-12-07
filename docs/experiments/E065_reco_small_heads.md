# E065：ReCo-Pの小さなMLPのhead（探り → 本番）。隠れ層4・8、近くのanchorのあり・なし

- 作成：2026-12-07 06:25 / 状態：完了（H65成立、12-07 07:23）
- 位置付け：
  - [E063](E063_reco_predictors.md)（H63不成立）で、streamごとの小さなMLP（P4、隠れ層16、約5.4 KB）は、同じビットでP0より+0.009 dB多く取った。しかし、headの費用で、λ0.008（約1 MBのファイル）では負になった。
  - E063の結論で記録した次の候補（headを小さくする形）を試す。headが小さければ、小さなファイルでの費用が下がる。
  - E063の教訓：探りの規則が全体の平均だけだと、λごとの崩れを見落とす。この探りの規則には、λごとに負でないことを入れる。

## 探りの方法（[`gsclab.probes.reco_predictors`](../../src/gsclab/probes/reco_predictors.py) `--hidden 4 8`）

- 対象：E063の探りと同じ、E053のO3 ＋ Aのseed 0の9本（本番の18本とは別のモデル）。
- 形（E063と同じ手順。隠れ層の大きさだけを変える）：
  - **P3(h)**：streamごとのMLP、入力x、隠れ層h。
  - **P4(h)**：streamごとのMLP、入力x ＋ 近くのanchorの平均と数、隠れ層h。
  - h = 4、8。比べる基準はP0（E062のhead）。E063のh = 16の数も、同じ9本で並べる。
- 正味の差：同じビットでのPSNRの差から、headの増分のバイトを、同じモデルの一様な曲線の傾きで換算して引く（E063と同じ）。

## 探りから本番への規則（探りの前に固定）

- 候補は、λごと（3本ずつ）の正味の差の平均が、3つのλすべてで0以上の形に限る。
- その中で、9本の正味の差の平均が最大の形を選ぶ。
- 候補がないか、選んだ形の平均が+0.004 dB未満なら、本番は回さず、「headを小さくしても、小さなファイルでの費用と得の釣り合いは変わらない」と記録する。
- 本番は、E062の18本で、選んだ形を容器にしてE062のstack（P0）と比べる。判定の基準（H63と同じ形）は、本番の前にこのノートに書く。

## 探りの結果（12-07 06:27〜06:35。W&B [analysis](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6zfmpu9y)）

- 06:26の1回目は、スクリプトで対象のrunを`--hidden 4 8`の後に並べたため、引数の読み取りで止まった（`nargs="+"`がrunの道も数として読んだ）。runを先に置いて、06:27に入れ直した。
- 9本の、P0に対する正味の差（headの増分の換算を引いたもの）：

  | 形 | 平均 | 正の本数 | λ0.0006 | λ0.002 | λ0.008 | 規則の候補 |
  |---|---|---|---|---|---|---|
  | P3(4) | +0.0065 dB | 8/9 | −0.000003 | +0.0139 | +0.0055 | ×（λ0.0006が負） |
  | P4(4) | +0.0068 dB | 7/9 | +0.0051 | +0.0116 | +0.0038 | ○ |
  | **P3(8)** | **+0.0082 dB** | 7/9 | +0.0038 | +0.0163 | +0.0045 | ○ |
  | P4(8) | +0.0078 dB | 6/9 | +0.0061 | +0.0202 | −0.0030 | ×（λ0.008が負） |

  - 参考：E063の同じ9本で、P4(16)は+0.0083 dB（λ0.008の平均は−0.0018 dB）。
- 規則（探りの前に固定）により、**P3(8)**（streamごとのMLP、入力x、隠れ層8。近くのanchorは使わない）を選んだ。平均が+0.004 dBを超えたので、本番を回す。P3(4)のλ0.0006の平均（−0.000003 dB）は実質0だが、規則（0以上）どおり外した。
- headの数は、標準化の52個 ＋ streamごとに225個（8 × 26 ＋ 8 ＋ 8 ＋ 1）× 3 ＋ βの1個で、728個（1,456 B）。P0（424 B）より約1 KB大きい。

## 本番の判定基準（事前固定。2026-12-07 06:36、本番の実装と実行の前）

- 本番の形：E062の容器（`gsclab.models.cosa_stack`）で、headをP3(8)にする（`reco_step_head = "mlp"`、`reco_step_hidden = 8`、近くのanchorなし。特徴のMLPは、activeなoffsetの数を読まない）。
  - MLPは、探りと同じ手順で合わせる（`gsclab.reco_recode.train_mlp`：ln wへのMSE、Adam 1,000回、乱数のseed 0、重み減衰1e-4）。α = 0.5、R = 2、βはE062と同じ。
- 対象：E062と同じ18本。比べる相手は、E062の容器（P0のstack）。
- **H65**：P3(8)のstack vs P0のstackで、次をすべて満たす（H63と同じ形）。
  - 18点の同じサイズでの対応のある差（kは、P0のstackの、同じシーン・seedの曲線のその点の傾き）が、平均 > 2 SE、かつ、どの1点を除いても平均 > 0。seed 1の9点だけでも、同じ条件を満たす。
  - 3シーン × 2 seedの平均の曲線どうしで、PSNRのBD-rate ≤ −0.5%、SSIM・LPIPSのBD-rate ≤ 0。
  - 全runで、復号の確認（E062と同じ項目）が通る。
- 予想：同じサイズで+0.004〜+0.01 dB。
- その後の分岐（事前に固定）：
  - 成立 → 学習を変えない符号化の容器のheadを、P3(8)にする。
  - 不成立 → P0のままにする。どこで失ったか（λごとの、同じビットでの得とheadのバイト）を記述で分けて記録する。ReCo-Pのheadの形の探索は、ここで止める（予測器を豊かにする方向の残りの得は、+0.005 dB前後で、18点の判定の境目にある）。

## 実行

- 探り：tmux `e065x`、[`scripts/analysis/probe_E065x.sh`](../../scripts/analysis/probe_E065x.sh)（4.5 GB、4スレッド）。
- 本番の実装（判定基準の後）：[`gsclab.stack_recode`](../../src/gsclab/stack_recode.py) `--head p3`（E063のP4の道で、近くのanchorなし・隠れ層8）。集計は`gsclab.analysis.reco_predictors --exp E065`。テスト：近くのanchorなしのMLPのheadで、組み立てた容器の往復が、符号器と同じ倍率をbit単位で導く。
- 本番：tmux `e065p`、[`scripts/analysis/probe_E065.sh`](../../scripts/analysis/probe_E065.sh)（4.5 GB、4スレッド）。

## 経過

- 12-07 06:39〜07:22、本番の18本（tmux `e065p`、1本約2.3分）。全runで確認が通った。

## 結論（2026-12-07 07:23）

- **判定：H65成立**（事前の規則）。P3(8)のstack vs P0のstack（E062）：
  - 同じサイズでの差は、18点で+0.0077 ± 0.0024 dB（15/18が正、drop-oneの最小 +0.0064）。seed 1の9点で+0.0069 ± 0.0022 dB（drop-oneの最小 +0.0055）。
  - 平均の曲線のBD-rateは、PSNR −0.70%、SSIM −0.09%、LPIPS −0.01%。BD-PSNRは+0.0085 dB。
  - λごとの同じサイズでの差は、0.0006で+0.0108、0.002で+0.0105、0.008で+0.0019 dB。headを約1.5 KBにしたことで、E063で負だったλ0.008も正になった。
- 事前の分岐（成立）：学習を変えない符号化の容器のheadを、P3(8)にする（`gsclab.stack_recode --head p3`の形）。
- 記述：
  - 同じビットでの差は、P3(8)が+0.0278 dB、同じ処理の中のP0が+0.0193 dB、理想w(0.5)が+0.0411 dB。P3(8)は、理想の約68%を取った（P0は約47%）。
  - SSIMの差の平均は+0.00004、LPIPSの差の平均は−0.00003。
  - **容器の合計（E056・E057・E059 ＋ ReCo-P/sのhead P3(8)）は、元のO3に対してPSNRのBD-rate −5.71%**（SSIM −4.14%、LPIPS −3.50%、BD-PSNR +0.0737 dB）。同じサイズでの差は+0.0678 ± 0.0065 dB（18/18が正）、seed 1の9点で+0.0641 ± 0.0078 dB。E062（headがP0）の−5.04%から、−0.67ポイント進んだ。
- ReCo-Pのheadの形は、ここで決める。残りの理想との差（約+0.013 dB）は、18点の判定の境目より小さい。


## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.reco_predictors` が自動生成）

runの数：18/18

| シーン | λ | seed | P0のstack（E062）：PSNR / B | P3(8)のstack：PSNR / B（サイズの差） | PSNRの差 | head B | 同じビット：P3(8) / P0（どちらも学習済みの点に対して） | 確認 | W&B |
|---|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 0 | 29.840 / 5,445,498 | 29.841 / 5,446,546（+0.019%） | +0.0010 | 1,456 | +0.0063 / +0.0050 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mj7xvuls) |
| counter | 0.002 | 0 | 29.429 / 3,019,934 | 29.440 / 3,020,962（+0.034%） | +0.0108 | 1,456 | +0.0269 / +0.0159 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/l9sg5kyj) |
| counter | 0.008 | 0 | 27.782 / 1,054,898 | 27.787 / 1,055,932（+0.098%） | +0.0046 | 1,456 | +0.0195 / +0.0156 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tlwnra47) |
| kitchen | 0.0006 | 0 | 31.804 / 5,866,192 | 31.806 / 5,867,222（+0.018%） | +0.0017 | 1,456 | +0.0172 / +0.0161 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/my52r7k5) |
| kitchen | 0.002 | 0 | 31.199 / 2,873,991 | 31.214 / 2,875,025（+0.036%） | +0.0146 | 1,456 | +0.0286 / +0.0143 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0ebsx1tx) |
| kitchen | 0.008 | 0 | 29.387 / 939,536 | 29.387 / 940,562（+0.109%） | +0.0000 | 1,456 | +0.0123 / +0.0114 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tlek8pej) |
| bonsai | 0.0006 | 0 | 33.021 / 4,722,574 | 33.052 / 4,723,554（+0.021%） | +0.0308 | 1,456 | +0.0272 / -0.0031 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/i3el0elj) |
| bonsai | 0.002 | 0 | 32.368 / 2,420,241 | 32.395 / 2,421,245（+0.041%） | +0.0273 | 1,456 | +0.0518 / +0.0250 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/a1k3dwxw) |
| bonsai | 0.008 | 0 | 30.475 / 913,483 | 30.469 / 914,512（+0.113%） | -0.0060 | 1,456 | +0.0563 / +0.0612 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/heehxcca) |
| counter | 0.0006 | 1 | 29.872 / 5,444,780 | 29.878 / 5,445,819（+0.019%） | +0.0060 | 1,456 | +0.0190 / +0.0127 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/86stb1cn) |
| counter | 0.002 | 1 | 29.503 / 2,989,624 | 29.504 / 2,990,643（+0.034%） | +0.0003 | 1,456 | +0.0220 / +0.0218 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4ds3rcwn) |
| counter | 0.008 | 1 | 28.361 / 1,033,826 | 28.375 / 1,034,849（+0.099%） | +0.0145 | 1,456 | +0.0152 / +0.0016 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rx3w6fyv) |
| kitchen | 0.0006 | 1 | 31.664 / 5,872,773 | 31.681 / 5,873,801（+0.018%） | +0.0178 | 1,456 | +0.0287 / +0.0101 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/p1qb7zx5) |
| kitchen | 0.002 | 1 | 31.048 / 2,874,781 | 31.048 / 2,875,799（+0.035%） | +0.0006 | 1,456 | +0.0335 / +0.0329 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hdgy5374) |
| kitchen | 0.008 | 1 | 29.449 / 920,595 | 29.457 / 921,631（+0.113%） | +0.0075 | 1,456 | +0.0310 / +0.0237 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1mwd07xt) |
| bonsai | 0.0006 | 1 | 33.057 / 4,723,839 | 33.066 / 4,724,912（+0.023%） | +0.0086 | 1,456 | +0.0256 / +0.0170 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/x7jx7r2e) |
| bonsai | 0.002 | 1 | 32.339 / 2,412,469 | 32.351 / 2,413,475（+0.042%） | +0.0121 | 1,456 | +0.0612 / +0.0485 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/t9zswvj4) |
| bonsai | 0.008 | 1 | 30.554 / 926,922 | 30.555 / 927,954（+0.111%） | +0.0010 | 1,456 | +0.0189 / +0.0174 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4cbur4cd) |

- **H65：成立**（同じサイズでの差：18点 +0.0077 ± 0.0024 dB（15/18が正、drop-oneの最小 +0.0064）、seed 1の9点 +0.0069 ± 0.0022 dB（drop-oneの最小 +0.0055）。平均の曲線のBD-rate：PSNR -0.70%、SSIM -0.09%、LPIPS -0.01%。BD-PSNR +0.0085 dB。基準：PSNRのBD-rate ≤ -0.5%、SSIM・LPIPS ≤ 0、雑音を見る条件、全runの確認）
- 記述（18本）：同じビットでの差の平均は、P3(8) +0.0278 dB、P0（同じ処理の中で）+0.0193 dB、理想w(0.5) +0.0411 dB。headのバイトの平均 1,456 B（P0は424 B）。SSIMの差の平均 +0.00004、LPIPSの差の平均 -0.00003
<!-- results:end -->
