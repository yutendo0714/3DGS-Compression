# E013：Orbit-TのG3 — 3シーン×3レートでの一般性と、回転そのものの寄与

- 作成：2026-11-08 04:55（目的・仮説・判定基準は結果を見る前に固定） / 状態：完了（2026-11-14、H13・H13-Qとも成立 → Phase 2＝[E019](E019_orbit_int.md)）
- W&B：group `E013`
- 前提：
  - [E012](E012_orbit_training_replicates.md)でH12が成立した。playroomで、回転＋ステップ（O3）は公式float（O0）に対して、3 seed平均の曲線でBD-rate PSNR −14.1%、SSIM −11.6%、LPIPS −8.1%。
  - 事前規則により、G3（[DECISION_GATES](../proposals/COSA_GS_Research_Proposals_2026-10-15/experiments/DECISION_GATES.md)：3 scene×3 rateのPareto利得）へ進む。回転の寄与を分けるため、チャネル別ステップだけ（O1）も複数seedで学習する。

## 方法

- 系：E011と同じ3つ。
  - O0：公式float
  - O1：`model.orbit_channel_steps=true`
  - O3：`model.orbit_rotation=true model.orbit_channel_steps=true`
- シーン（playroom以外の3つ）：
  - deep_blending/drjohnson：λ = 0.001、0.004、0.016
  - mipnerf360/room：λ = 0.0006、0.002、0.008
  - mipnerf360/garden：λ = 0.0006、0.002、0.008
  - Deep Blendingの屋内、Mip-NeRF 360の屋内と屋外を1つずつ含む。Mip-NeRF 360のλは、公式5点の両端と中央。
- seed：0と1。計54 run（3シーン×3λ×3系×2 seed）。
- 投入：`scripts/train/queue_E013.sh`。2本並行で、garden（メモリが大きい）が同時に2本走らないよう、A = drjohnson・room、B = gardenに分ける。各キューの中は、seed 0をすべて先に、λは中央から。
- 評価：E011・E012と同じ（実bitstream、テスト視点のPSNR・SSIM・LPIPS）。
- 集計：シーンごとに、2 seedの平均で作った3点曲線どうしのBD-rateを出す（PCHIP、共通区間、PSNR・SSIM・LPIPS）。あわせて、E012と同じブートストラップ（セルごとにseedを復元抽出、2000回、乱数seed 0）の5〜95パーセンタイルを出す。
- 記述のみ：同じλどうしのサイズとPSNRの平均差、streamごとのバイト（latentから特徴への移動）、学習したQの回転の大きさ。

## 仮説と判定基準（事前固定）

- **H13（一般性）**：O3 vs O0について、次の3つをすべて満たす。
  - 平均の曲線どうしのPSNRのBD-rateが −5%以下のシーンが、3つのうち2つ以上。
  - +2%を超えるシーンが無い。
  - SSIMとLPIPSのBD-rateの3シーン平均が、ともに0以下。
- **H13-Q（回転の寄与）**：O3 vs O1について、次の2つをともに満たす。
  - PSNRのBD-rateの3シーン平均が −2%以下。
  - 0以下のシーンが2つ以上。

判定：

- H13とH13-Qがともに成立 → Orbit-T（回転を含む）は一般性あり。Phase 2（int版への移植）を設計する。土台は崩壊の無いQATのF2（E004）、2シーン×3レート、復号シンボルのビット一致検査。続いて全シーンの評価（Phase 3）へ進む。
- H13だけ成立 → 利得は一般的だが、回転そのものの寄与は示せない、と記録する。論文としての主張は「学習するチャネル別ステップ（対角のゲージ）」に弱まる。
- H13不成立 → playroomに限った改善として記録する（DECISION_GATES G3：「1 sceneしか改善しないなら、Scene-specific success」）。

## 実行メモ

- 2026-11-09 11:53：E013の見通しを、実際のrunの時間から計算し直した。gardenが1本約5.8時間、roomが約3.4時間、drjohnsonが約2.9時間（3本並行のとき）。
  - 3シーンのseed 0が揃うのは11/10の昼ごろ。
  - 全54 runが揃うのは11/12の午後〜夜ごろ。
  - 終わりの時刻は、gardenのキュー（B）で決まる。2本のgardenはGPUメモリに同時に載らないので、Bを手伝う枠は作れない。
- 2026-11-09 11:53：3本目の枠が空いたとき用に、キューAの手伝い（tmux `e013c`、`scripts/train/queue_E013_helper.sh`）を用意した。
  - E017のキューが終わってから始まる。
- 2026-11-10 01:41：3本目の枠の順番を、E018 → E017 → キューAの手伝い、に変えた（手伝いは、走り出す前に一度止めて、E017の後に用意し直した）。E013のrunの一覧・系・seedは変えていない。
  - キューAと同じrunの一覧を、後ろから回す（room seed 1の最後のλ・最後の系から）。
  - `gsclab.launch`は、終わったrunと、生きている別のlauncherが学習中のrun（`launch.lock`）を飛ばす。そのため、AとCは真ん中で出会い、同じrunを二重には学習しない。
  - runの一覧・系・seed・判定基準は事前登録のままで、順番だけが違う。

## 結論（2026-11-14 08:00）

- **判定：H13成立、H13-Q成立 → Orbit-T（回転を含む）は一般性あり。Phase 2（整数版、F2の土台）へ**（事前規則）。
  - O3 vs O0（PSNRのBD-rate、5〜95パーセンタイル）：drjohnson −15.93%（−34.13%〜+7.03%）、room −8.37%（−11.28%〜−5.37%）、garden −5.85%（−7.19%〜−4.48%）。3シーンとも−5%以下。
  - SSIM・LPIPSも3シーンとも0未満（SSIM −10.38%・−8.17%・−6.54%、LPIPS −8.00%・−8.08%・−6.28%）。
  - O3 vs O1（回転そのものの寄与）：drjohnson +3.15%、room −4.89%、garden −5.18%。3シーン平均−2.31%で、0以下は2シーン。
  - 全54 runで`decode_check`がOK（復号した属性は、どの成分も学習済みの値から0.5ステップ以内、maskは一致）。
- **シーンによる違い**（記述）：
  - drjohnsonでは、ステップだけ（O1）がO0に対して−18.50%で、O3（−15.93%）より良かった。区間も広い（O3 vs O0で−34%〜+7%）。
  - roomとgardenでは、回転が得の大部分を出した（O1 vs O0は−3.87%・−0.70%、O3 vs O0は−8.37%・−5.85%）。区間も狭い。
  - 学習なしの調査（[2026-11-10_orbit_mechanism.md](../research_log/2026-11-10_orbit_mechanism.md)の§2）と合う。gardenは、O3で残差のエネルギーの集中（上位4軸に61.6%）とステップの幅（0.15〜4.39）が最も大きかったシーン。drjohnsonは、O1でもビットがある程度集まっていた。
- W&B：
  - deep_blending/drjohnson O0：λ=0.001 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mosoleb9)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5slwcijb)、λ=0.004 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ipkrtykh)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7oj53cee)、λ=0.016 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fae6wq6w)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/edheaj7v)
  - deep_blending/drjohnson O1：λ=0.001 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ab46pomx)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8637r804)、λ=0.004 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/dche4lsj)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/yc7q54qu)、λ=0.016 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/yfewv45t)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hq8at0bl)
  - deep_blending/drjohnson O3：λ=0.001 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/od603chd)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/flaoahai)、λ=0.004 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fb7gjny8)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/jomi6cxr)、λ=0.016 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/681wakxk)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0obcvrez)
  - mipnerf360/garden O0：λ=0.0006 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/vjwjppn6)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1jhd6gqu)、λ=0.002 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tnmt9chz)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/95bih5kq)、λ=0.008 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/l7vryip2)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rn52bmcj)
  - mipnerf360/garden O1：λ=0.0006 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ebrpprmi)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/uqt803ls)、λ=0.002 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0kk58yhi)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/bhaw2qva)、λ=0.008 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/anhgwmdh)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nuwn9be0)
  - mipnerf360/garden O3：λ=0.0006 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hyxzq5t4)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/p8bqowx3)、λ=0.002 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/h830uxcb)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7v1k0rec)、λ=0.008 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fq2zb3z7)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7xvl6x8i)
  - mipnerf360/room O0：λ=0.0006 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/u4rqtdvc)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/19654vn6)、λ=0.002 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hlvqq4wc)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9auk6g9p)、λ=0.008 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mczd1ffo)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1dxkw7ca)
  - mipnerf360/room O1：λ=0.0006 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3q06ez77)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nvblc3kg)、λ=0.002 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/x95hmdns)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gsd1d7n6)、λ=0.008 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/szz62uos)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ua25bmw4)
  - mipnerf360/room O3：λ=0.0006 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/blkqorqa)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/63diw5ce)、λ=0.002 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/dpaz9ufd)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/u5vwqv4s)、λ=0.008 [seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2gghgul0)・[seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gdmyc4sz)
- **次**（事前規則）：
  - Phase 2：[E019](E019_orbit_int.md)（整数版、F2の上、playroom・room × 3レート × 2 seed）を事前登録し、2026-11-14 07:55に始めた。
  - 固定したKLTとの比較：[E020](E020_orbit_klt.md)（room × 3レート × 2 seed）を事前登録し、07:58に始めた。SHTC型の対照で、学習する回転の新規性の線引きに使う。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.orbit_g3` が自動生成）

**deep_blending/drjohnson**

| λ | 系 | 完了seed | PSNR 平均 | SSIM 平均 | LPIPS 平均 | 全体 B 平均 | latent % | 特徴 % |
|---|---|---|---|---|---|---|---|---|
| 0.001 | O0 | 2/2 | 29.777 | 0.9057 | 0.2568 | 3,631,004 | 5.72 | 44.84 |
| 0.001 | O1 | 2/2 | 29.877 | 0.9070 | 0.2554 | 3,617,543 | 5.42 | 44.68 |
| 0.001 | O3 | 2/2 | 29.941 | 0.9081 | 0.2547 | 3,563,216 | 4.15 | 45.09 |
| 0.004 | O0 | 2/2 | 29.576 | 0.9006 | 0.2731 | 1,684,512 | 9.56 | 30.46 |
| 0.004 | O1 | 2/2 | 29.713 | 0.9023 | 0.2708 | 1,652,390 | 9.65 | 29.18 |
| 0.004 | O3 | 2/2 | 29.661 | 0.9016 | 0.2717 | 1,621,240 | 7.67 | 29.53 |
| 0.016 | O0 | 2/2 | 28.817 | 0.8831 | 0.3084 | 659,582 | 12.97 | 13.42 |
| 0.016 | O1 | 2/2 | 28.869 | 0.8845 | 0.3070 | 657,094 | 12.73 | 14.12 |
| 0.016 | O3 | 2/2 | 28.939 | 0.8849 | 0.3056 | 655,596 | 11.49 | 15.49 |

| 比較 | PSNR（5〜95%） | SSIM（5〜95%） | LPIPS（5〜95%） |
|---|---|---|---|
| O3 vs O0 | -15.93%（-34.13% 〜 +7.03%） | -10.38%（-22.58% 〜 +2.37%） | -8.00%（-16.71% 〜 +2.75%） |
| O1 vs O0 | -18.50%（-34.88% 〜 +3.56%） | -12.65%（-22.49% 〜 -2.52%） | -8.36%（-15.82% 〜 +1.02%） |
| O3 vs O1 | +3.15%（-10.32% 〜 +20.80%） | +1.88%（-3.13% 〜 +8.64%） | +0.43%（-2.50% 〜 +3.63%） |

**mipnerf360/room**

| λ | 系 | 完了seed | PSNR 平均 | SSIM 平均 | LPIPS 平均 | 全体 B 平均 | latent % | 特徴 % |
|---|---|---|---|---|---|---|---|---|
| 0.0006 | O0 | 2/2 | 32.104 | 0.9259 | 0.2048 | 4,117,197 | 5.58 | 50.05 |
| 0.0006 | O1 | 2/2 | 32.177 | 0.9261 | 0.2045 | 4,079,002 | 5.71 | 49.32 |
| 0.0006 | O3 | 2/2 | 32.213 | 0.9263 | 0.2038 | 3,960,479 | 5.17 | 48.04 |
| 0.002 | O0 | 2/2 | 31.787 | 0.9153 | 0.2331 | 2,090,574 | 7.13 | 41.75 |
| 0.002 | O1 | 2/2 | 31.815 | 0.9154 | 0.2327 | 2,064,212 | 7.29 | 40.60 |
| 0.002 | O3 | 2/2 | 31.835 | 0.9163 | 0.2306 | 2,010,362 | 6.39 | 39.18 |
| 0.008 | O0 | 2/2 | 30.820 | 0.8920 | 0.2831 | 762,112 | 9.81 | 27.43 |
| 0.008 | O1 | 2/2 | 30.852 | 0.8924 | 0.2827 | 754,787 | 9.42 | 26.51 |
| 0.008 | O3 | 2/2 | 30.886 | 0.8930 | 0.2816 | 740,932 | 6.96 | 27.52 |

| 比較 | PSNR（5〜95%） | SSIM（5〜95%） | LPIPS（5〜95%） |
|---|---|---|---|
| O3 vs O0 | -8.37%（-11.28% 〜 -5.37%） | -8.17%（-9.18% 〜 -7.17%） | -8.08%（-8.55% 〜 -7.61%） |
| O1 vs O0 | -3.87%（-7.34% 〜 -0.42%） | -1.86%（-2.94% 〜 -0.85%） | -2.05%（-2.67% 〜 -1.45%） |
| O3 vs O1 | -4.89%（-9.53% 〜 +0.26%） | -6.42%（-7.42% 〜 -5.38%） | -6.15%（-7.06% 〜 -5.21%） |

**mipnerf360/garden**

| λ | 系 | 完了seed | PSNR 平均 | SSIM 平均 | LPIPS 平均 | 全体 B 平均 | latent % | 特徴 % |
|---|---|---|---|---|---|---|---|---|
| 0.0006 | O0 | 2/2 | 27.305 | 0.8416 | 0.1602 | 11,921,955 | 3.17 | 52.84 |
| 0.0006 | O1 | 2/2 | 27.307 | 0.8415 | 0.1603 | 11,904,466 | 3.21 | 52.71 |
| 0.0006 | O3 | 2/2 | 27.309 | 0.8418 | 0.1598 | 11,718,744 | 2.88 | 52.19 |
| 0.002 | O0 | 2/2 | 26.388 | 0.7905 | 0.2519 | 4,748,946 | 5.21 | 48.74 |
| 0.002 | O1 | 2/2 | 26.387 | 0.7906 | 0.2518 | 4,721,238 | 5.06 | 48.54 |
| 0.002 | O3 | 2/2 | 26.413 | 0.7917 | 0.2502 | 4,579,346 | 4.24 | 47.74 |
| 0.008 | O0 | 2/2 | 24.310 | 0.6322 | 0.4166 | 1,017,269 | 8.62 | 33.34 |
| 0.008 | O1 | 2/2 | 24.333 | 0.6354 | 0.4137 | 1,017,946 | 7.96 | 32.55 |
| 0.008 | O3 | 2/2 | 24.330 | 0.6384 | 0.4101 | 969,331 | 4.84 | 32.19 |

| 比較 | PSNR（5〜95%） | SSIM（5〜95%） | LPIPS（5〜95%） |
|---|---|---|---|
| O3 vs O0 | -5.85%（-7.19% 〜 -4.48%） | -6.54%（-7.27% 〜 -5.81%） | -6.28%（-6.98% 〜 -5.57%） |
| O1 vs O0 | -0.70%（-1.53% 〜 +0.15%） | -1.17%（-1.47% 〜 -0.89%） | -1.10%（-1.79% 〜 -0.41%） |
| O3 vs O1 | -5.18%（-6.38% 〜 -4.01%） | -5.43%（-6.11% 〜 -4.71%） | -5.26%（-5.93% 〜 -4.58%） |

- H13（O3 vs O0：PSNR BD ≤ −5%のシーンが2つ以上、+2%超なし、SSIM・LPIPSの3シーン平均 ≤ 0）：成立（PSNR：drjohnson -15.93%、room -8.37%、garden -5.85%）
- H13-Q（O3 vs O1：PSNR BDの3シーン平均 ≤ −2%、0以下が2シーン以上）：成立（drjohnson +3.15%、room -4.89%、garden -5.18%）
- 判定：**Orbit-T（回転を含む）は一般性あり → Phase 2（int版、F2の土台）へ**

<!-- results:end -->
