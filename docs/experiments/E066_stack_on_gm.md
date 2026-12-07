# E066：学習を変えない符号化の容器を、GM（DL3DVで学んだ共有の幾何の符号器）の上に重ねる — GMの得は容器の上でも残るか

- 作成：2026-12-07 08:51（目的・仮説・判定基準・その後の分岐は、実装と実行の前に固定） / 状態：完了（12-07 14:33。H66は不成立）
- 位置付け：
  - 最終の方法の、学習を変えない部分は、[E062](E062_stack.md)・[E065](E065_reco_small_heads.md)の容器（`gsclab.models.cosa_stack`、headはP3(8)）にした。O3の開発用の18本（30,000回）で、元のO3に対してPSNRのBD-rate −5.71%。
  - 学習する部分の候補は、O3と、GM（[E047](E047_geo_context.md)。DL3DVの6シーンで学んだ共有の幾何の符号器を、送らずに持つ）である。
    - [E053](E053_anneal_all_arms.md)のAの後どうしで、GM vs O3は+0.034 ± 0.013 dB（14/18が正、drop-oneの最小+0.026。見える差）、BD-rateは−2.61% / −2.54% / −2.66%。
    - 新テーマの系で、Aの後にO3を見える差で上回るのは、GMとGDだけである。辞書を足したGDは、GMより良くない（GD vs GMは−0.004 ± 0.005 dB）。
  - GMの得と、容器の得は、重なりうる。
    - GMは、復号済みのanchorの近くの形を、属性の確率モデルの文脈に足す。ReCo-Pのheadは、その文脈（融合した文脈c）を入力に読む。
    - E059の寄せ（snap）は、ひとりのanchorを動かす。GMが読む近くの形も変わり、学習のときの形とずれる。
    - E057の座標の符号器は、幾何のstreamだけを変え、属性の文脈には触れない。E056のmaskの符号器は、復号済みの特徴からmaskを予測する。
  - 重なりが大きければ、GMの得は容器の上で消える。その場合、最終の方法にGM（DL3DVの事前学習と、その再現の[E051](E051_pretrain_seed.md)）を入れる理由がなくなる。最終の評価を設計する前に確かめる。
- 学習はしない。E053のAの後のrun（O3とGMの18本ずつ）を、容器で符号化し直す。

## 方法

- 対象：E053のO3 ＋ A（18本）とGM ＋ A（18本）。開発用の3シーン（counter・kitchen・bonsai）× λ 0.0006・0.002・0.008 × seed 0・1。
- 各runで（[`gsclab.stack_recode`](../../src/gsclab/stack_recode.py) `--exp E066 --head p3`。E065の本番と同じ手順）：
  1. E059の寄せのL：学習済みの状態をL = 0・1・2で寄せ、E057の座標とE056のmaskの容器（side）に符号化して、一番小さいLを選ぶ（E059の規則）。E059は、O3の30,000回のrunでしかLを選んでいないので、ここで選ぶ。
  2. 選んだLで寄せた状態に、ReCo-P/sのhead P3(8)を合わせ、容器（stack）を作る。E065と同じく、α = 0.5、R = 2で、βは、3つのstreamのビットが寄せた状態のビットを超えないように解く。
  3. 新しい復号器で容器を復号し、E062と同じ項目を確かめる。sideとstackを、テスト視点で評価する（COSAのevaluate_viewsと同じ指標を、2回に分けて測る）。
- GMの容器のクラス：`gsclab.models.cosa_stack_geo`（新規）。`cosa_stack`と同じ組み立てを、`cosa_orbit_geo`の上に置く。
  - 共有の幾何の部品は、学習のときと同じく、容器に入れない。復号器が設定から作り、指紋で確かめる。
- 比べ（どれも、同じシーン・λ・seedの組。kは比べる相手の曲線の、その点の局所の傾き）：
  - R1（容器の得、系ごと）：stack vs 元の容器（runの`scene.bin`）。kは元の容器の曲線。同じ学習済みのモデルの上の比べなので、学習の揺れは入らない。
  - R2（GMの得、容器の上で）：GM ＋ stack vs O3 ＋ stack。kはO3 ＋ stackの曲線。E053のGM vs O3（Aの後どうし、元の容器）と並べる。
  - R3（重なり）：点ごとの、R2の差 − E053のGM vs O3の差。平均 ± SE。
  - 記述：選ばれたL、streamごとのバイトの差（stack − 元の容器）、同じビットでのPSNRの差（ReCo-Pの得）を、系ごとに並べる。最終の方法の像として、GM ＋ stack vs O3（元の容器）も書く。

## 仮説と判定基準（事前に固定）

- **H66**（GMの得は、容器の上でも見える差で残る）：GM ＋ stack vs O3 ＋ stackで、次をすべて満たす。
  - 18点の同じサイズでの対応のある差が、平均 > 2 SE、かつ、どの1点を除いても平均 > 0。
  - 3シーン × 2 seedの平均の曲線どうしで、PSNRのBD-rate < 0、SSIM・LPIPSのBD-rate ≤ 0。
  - 36本すべてで、復号の確認（E062と同じ項目）が通る。
- 予想：GMの得は、ReCo-Pの得の一部と重なり、+0.02〜+0.03 dBに少し縮む。H66の成立・不成立は、五分五分と見る（E053のGM vs O3の2 SEは0.026 dB）。

## その後の分岐（事前に固定）

- 成立 → 最終の方法の学習する部分の候補に、GMを残す。決めるのは、E051（事前学習のseed 1で学び直したGMb・GDb）と、そのAの後の読み直し（E053の部分b）を見てから。
- 不成立 → 最終の方法の学習する部分は、O3（＋ A）にする。「GMの得は、学習を変えない符号化の上では見える差で残らない」と記録する。R3で、重なり（平均が負で、−2 SEを超える）か、揺れの中か、を分けて書く。E051は、GPUの順番のまま回して記録するが、最終の方法の決め手にはしない。
- どちらでも、最終の評価（取っておいた10シーン）は、別のノートで事前登録する。

## 実行

- 実装（判定基準の後）：
  - `gsclab.models.cosa_stack_geo`（GMの容器と、そのside）。テスト：小さな合成のGM（シーンごとの幾何の符号器）で、組み立てた容器の往復が、符号器と同じ倍率と値を導く。
  - `gsclab.stack_recode --exp E066`：runの学習のモジュール（O3か、GM）から容器のクラスを選び、E059の報告がなければ、Lをその場で選ぶ。
  - 集計：`gsclab.analysis.stack_gm`（R1〜R3とH66。このノートの結果の欄を書く）。
- probe：tmux `e066p`、`scripts/analysis/probe_E066.sh`（GPU 4.5 GB、4スレッド。`gsclab.gpuroom`で空きを確かめてから）。1本は約3〜4分の見込み（E065の本番は約2.3分で、Lを選ぶ符号化が増える）。

## 経過

- 12-07 09:05、実装の後の試し（判定に使わない。GMのcounter λ0.008 seed 0、W&Bなし。出力は消した）：確認がすべて通り、GPUのピークは4.0 GiBだった。
  - E059の規則で、L = 0が選ばれた。sideの容器は、L = 0・1・2で1,084,179・1,090,507・1,098,246 B。GMでは、寄せるとsideの容器がかえって大きくなる（O3の30,000回のrunでは、E059は18本ともL = 2を選んだ）。
- 12-07 09:10:55、本番（tmux `e066p`、36本）を始めた。
- 12-07 14:33:31、36本が終わった（5時間23分。1本は約9分で、見込みの3〜4分より長かった。Lを選ぶ3回の符号化と、2回に分けた評価のため）。36本とも確認が通った。GPUのピークは4.04 GiB。
- 12-07 14:38、R1の内訳（sideとReCo-Pに分けた得）と点ごとの表を、集計に足した（結果を見た後に足した記述。判定には使わない）。

## 結論

- **H66：不成立**（事前の規則のとおり）。
  - R2（GM ＋ stack vs O3 ＋ stack）の同じサイズでの差は、+0.0234 ± 0.0118 dB（13/18が正、drop-oneの最小+0.0164、t = 1.98）。平均は2 SE（0.0237 dB）に0.0002 dB届かない。境界のすぐ下だが、規則どおり、見える差とはしない。
  - ほかの条件は満たした。平均の曲線のBD-rateはPSNR −2.07%、SSIM −1.28%、LPIPS −1.19%（BD-PSNR +0.026 dB）で、36本とも確認が通った。
  - 予想（+0.02〜+0.03 dBに縮み、成立は五分五分）のとおりだった。
- 事前に決めた分岐：
  - 最終の方法の学習する部分は、O3（＋ A）にする。
  - 「GMの得は、学習を変えない符号化の上では見える差で残らない」と記録する。
  - E051（事前学習のseed 1）は、GPUの順番のまま回して記録するが、最終の方法の決め手にはしない。
- R3（重なり）：−0.0109 ± 0.0049 dB（4/18が正、t = −2.24）。平均が負で−2 SEを超えるので、揺れではなく重なりと分類する。GMの得（元の容器どうしで+0.034 dB）のおよそ3分の1が、容器と重なって消えた。
- 重なりの場所（記述。結果の後に足した内訳）：重なりは寄せ（side）の部分にあり、ReCo-Pの部分にはない。
  - side vs 元の容器：O3は+0.0409 ± 0.0047 dB、GMは+0.0216 ± 0.0019 dB。GM − O3は−0.0193 ± 0.0044 dB（3/18が正）。
  - ReCo-P（stack vs side）：O3は+0.0225 ± 0.0029 dB、GMは+0.0303 ± 0.0046 dB。GM − O3は+0.0077 ± 0.0047 dB（12/18が正）。ReCo-Pの得は、GMの上で小さくならない。事前に考えた重なりの仕組み（GMの文脈と、それを読むReCo-Pのhead）は当たらなかった。
  - GMで寄せると、属性のビットが増える。stack − 元の容器は、anchor latentがO3の−0.0 KBに対して+6.4 KB、特徴がO3の+14.5 KBに対して+20.6 KBだった。
  - そのためE059の規則は、GMでは小さいLを選んだ（L = 0 / 1 / 2が3 / 10 / 5本。O3は18本ともL = 2）。幾何のstreamの減りは、O3の−88.2 KBに対してGMは−66.2 KBで、22 KB小さい。
  - λ0.008（ファイルの中で幾何の割合が大きい）で、sideの得の差が一番大きい。O3は+0.040〜+0.077 dB、GMは+0.014〜+0.030 dBだった。
  - 試しで見たとおり、GMの文脈は近くのanchorの形を読む。寄せると、その形が学習のときとずれる。これと合う。
- GMの得の偏り（記述）：
  - E053の読み（+0.034 dB）は、2点に寄っている。counter・kitchenのseed 0、λ0.008で、+0.171・+0.162 dBだった。
  - この2点では、O3のseed 0がseed 1より約0.15 dB低い（counter 28.446 vs 28.610 dB、kitchen 29.636 vs 29.789 dB）。GMは、seed 0と1でほぼ揃っている。
  - 2点を除くと、E053の読みは+0.018 dB、R2は+0.009 dBになる。drop-oneの規則は1点しか除かないので、2点への偏りは拾わない。
  - GMがλ0.008での学習の不安定を減らしているのか、O3のseed 0がたまたま揺れたのかは、この18点では分けられない。
  - 12-07 15:26の追記（記述。学習の途中の評価から）：counterのO3 seed 0（E023）は、λ0.008の30,000回の学習の最後の5,000回で、テスト視点のPSNRが28.166から27.766 dBへ0.40 dB下がっていた。λ0.008のO3・GM × counter・kitchen × 2 seedの8本で、25,000回から30,000回の間に下がったのはこの1本だけで、ほかは上がっている。Aの段で28.446 dBまで戻ったが、seed 1（28.610 dB）にはまだ0.16 dB届かない。kitchenのO3 seed 0は、30,000回ではseed 1と0.05 dBの差で、差が開いたのはAの段の得の違い（seed 0で+0.266、seed 1で+0.369 dB）による。
- 容器の得（R1）：
  - O3（開発用のAの後のrun）：同じサイズで+0.0634 ± 0.0056 dB（18/18が正）。BD-rateはPSNR −5.01%、SSIM −3.93%、LPIPS −3.45%。E062・E065の30,000回のrun（E023・E039）では−5.71%だった。
  - GM：+0.0519 ± 0.0051 dB（18/18が正）、BD-rate −4.53%。
- 最終の方法の像：O3 ＋ A ＋ stack（headはP3(8)）。参考までに、GM ＋ stack vs O3（元の容器）は+0.0869 dB（BD-rate −7.03%）だが、規則によりGMは入れない。
- 次：
  - 最終の評価（取っておいた10シーン）は、別のノートで事前登録する。比べるのはO3 ＋ A ＋ stackと、O3。E055のS4の結果は、最終の方法の部品に関わらないので、待たずに設計を始める。
  - 記録だけ（新テーマの次の形の候補。どれも捨てない）：GMの文脈と寄せがぶつかる、という今回の分かったことから、寄せてからAの段を回す形（GMの文脈が、寄せた形を学ぶ）。O3にも同じ形が考えられる。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.stack_gm` が自動生成）

runの数：O3 18/18、GM 18/18

| シーン | λ | seed | 系 | L | 元の容器：PSNR / B | stack：PSNR / B | stack − 元：PSNR / サイズ | 同じビット：ReCo-P | 確認 | W&B |
|---|---|---|---|---|---|---|---|---|---|---|
| counter | 0.002 | 0 | O3 | 2 | 29.804 / 3,158,012 | 29.817 / 3,069,542 | +0.0135 / -2.801% | +0.0146 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fq4qc125) |
| counter | 0.002 | 0 | GM | 1 | 29.846 / 3,149,661 | 29.866 / 3,082,118 | +0.0199 / -2.144% | +0.0236 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4bd0tsma) |
| counter | 0.002 | 1 | O3 | 2 | 29.797 / 3,139,015 | 29.834 / 3,048,651 | +0.0363 / -2.879% | +0.0351 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/r1va7ee3) |
| counter | 0.002 | 1 | GM | 2 | 29.861 / 3,148,249 | 29.887 / 3,074,069 | +0.0261 / -2.356% | +0.0266 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nad72bsi) |
| kitchen | 0.002 | 0 | O3 | 2 | 31.544 / 3,010,605 | 31.574 / 2,930,639 | +0.0294 / -2.656% | +0.0320 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kn797lsk) |
| kitchen | 0.002 | 0 | GM | 1 | 31.527 / 3,017,294 | 31.560 / 2,954,823 | +0.0324 / -2.070% | +0.0334 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/e6brjpi7) |
| kitchen | 0.002 | 1 | O3 | 2 | 31.495 / 3,001,993 | 31.531 / 2,923,154 | +0.0351 / -2.626% | +0.0403 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pcmzf1pr) |
| kitchen | 0.002 | 1 | GM | 1 | 31.559 / 3,004,324 | 31.592 / 2,940,612 | +0.0327 / -2.121% | +0.0307 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/am1jbuvv) |
| bonsai | 0.002 | 0 | O3 | 2 | 32.938 / 2,558,502 | 32.959 / 2,472,757 | +0.0207 / -3.351% | +0.0266 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nm5q6o85) |
| bonsai | 0.002 | 0 | GM | 2 | 32.938 / 2,558,827 | 33.023 / 2,519,807 | +0.0854 / -1.525% | +0.0973 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/784djwfj) |
| bonsai | 0.002 | 1 | O3 | 2 | 32.950 / 2,555,426 | 32.978 / 2,457,538 | +0.0281 / -3.831% | +0.0214 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1g7toh4b) |
| bonsai | 0.002 | 1 | GM | 1 | 32.957 / 2,553,321 | 32.984 / 2,507,507 | +0.0272 / -1.794% | +0.0340 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0425uiap) |
| counter | 0.008 | 0 | O3 | 2 | 28.446 / 1,092,634 | 28.455 / 1,058,652 | +0.0091 / -3.110% | +0.0072 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/g02euzoi) |
| counter | 0.008 | 0 | GM | 0 | 28.622 / 1,097,291 | 28.630 / 1,085,638 | +0.0073 / -1.062% | +0.0073 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ei1tdvyd) |
| counter | 0.008 | 1 | O3 | 2 | 28.610 / 1,091,551 | 28.620 / 1,050,718 | +0.0100 / -3.741% | +0.0145 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qfiqvieh) |
| counter | 0.008 | 1 | GM | 1 | 28.631 / 1,102,247 | 28.656 / 1,078,861 | +0.0246 / -2.122% | +0.0215 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ofq3r0p5) |
| kitchen | 0.008 | 0 | O3 | 2 | 29.636 / 983,548 | 29.655 / 949,885 | +0.0194 / -3.423% | +0.0127 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/yjlys6qh) |
| kitchen | 0.008 | 0 | GM | 1 | 29.779 / 972,779 | 29.810 / 959,219 | +0.0313 / -1.394% | +0.0355 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/prn97r0e) |
| kitchen | 0.008 | 1 | O3 | 2 | 29.789 / 970,382 | 29.817 / 934,183 | +0.0274 / -3.730% | +0.0293 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ugdh4fgq) |
| kitchen | 0.008 | 1 | GM | 0 | 29.800 / 975,447 | 29.827 / 964,602 | +0.0274 / -1.112% | +0.0274 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/llpsb7gy) |
| bonsai | 0.008 | 0 | O3 | 2 | 30.879 / 962,244 | 30.909 / 927,682 | +0.0304 / -3.592% | +0.0343 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/toewn7in) |
| bonsai | 0.008 | 0 | GM | 0 | 30.964 / 972,937 | 31.013 / 963,309 | +0.0490 / -0.990% | +0.0490 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0lt6rze0) |
| bonsai | 0.008 | 1 | O3 | 2 | 30.908 / 967,218 | 30.928 / 939,502 | +0.0196 / -2.866% | +0.0243 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/dreq34er) |
| bonsai | 0.008 | 1 | GM | 1 | 30.975 / 975,341 | 30.998 / 961,157 | +0.0230 / -1.454% | +0.0259 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6alqrh7y) |
| counter | 0.0006 | 0 | O3 | 2 | 30.255 / 5,709,418 | 30.265 / 5,576,251 | +0.0092 / -2.332% | +0.0103 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zcbwotqp) |
| counter | 0.0006 | 0 | GM | 1 | 30.261 / 5,696,566 | 30.276 / 5,596,761 | +0.0148 / -1.752% | +0.0085 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qbggd7sm) |
| counter | 0.0006 | 1 | O3 | 2 | 30.262 / 5,720,411 | 30.277 / 5,589,192 | +0.0149 / -2.294% | +0.0141 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qax4nwno) |
| counter | 0.0006 | 1 | GM | 2 | 30.273 / 5,692,511 | 30.285 / 5,583,314 | +0.0124 / -1.918% | +0.0181 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nqww78xi) |
| kitchen | 0.0006 | 0 | O3 | 2 | 32.192 / 6,119,496 | 32.216 / 6,001,818 | +0.0236 / -1.923% | +0.0305 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/uyuexqf8) |
| kitchen | 0.0006 | 0 | GM | 1 | 32.185 / 6,100,359 | 32.201 / 6,038,874 | +0.0159 / -1.008% | +0.0161 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/865vkzxs) |
| kitchen | 0.0006 | 1 | O3 | 2 | 32.211 / 6,124,164 | 32.224 / 6,005,088 | +0.0126 / -1.944% | +0.0163 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kc93e46j) |
| kitchen | 0.0006 | 1 | GM | 1 | 32.191 / 6,117,304 | 32.228 / 6,026,049 | +0.0364 / -1.492% | +0.0321 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/z0282ld0) |
| bonsai | 0.0006 | 0 | O3 | 2 | 33.724 / 4,988,767 | 33.742 / 4,851,759 | +0.0176 / -2.746% | +0.0114 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/xpx1ku4t) |
| bonsai | 0.0006 | 0 | GM | 2 | 33.718 / 4,957,971 | 33.758 / 4,835,487 | +0.0396 / -2.470% | +0.0421 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9my46ylc) |
| bonsai | 0.0006 | 1 | O3 | 2 | 33.673 / 4,964,313 | 33.737 / 4,816,634 | +0.0638 / -2.975% | +0.0513 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6cjg77ml) |
| bonsai | 0.0006 | 1 | GM | 2 | 33.681 / 4,984,113 | 33.726 / 4,846,615 | +0.0446 / -2.759% | +0.0358 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/cglssma7) |

R1（容器の得、系ごと。stack vs 元の容器、kは元の容器の曲線）：

| 系 | 同じサイズでの差（18点） | 平均の曲線のBD-rate PSNR / SSIM / LPIPS | 選ばれたL（0 / 1 / 2） | 同じビットでのReCo-Pの得 |
|---|---|---|---|---|
| O3 | +0.0634 ± 0.0056 dB（18/18が正、drop-oneの最小 +0.0608、見える差） | -5.01% / -3.93% / -3.45%、BD-PSNR +0.0684 dB | 0 / 0 / 18 | +0.0237 dB |
| GM | +0.0519 ± 0.0051 dB（18/18が正、drop-oneの最小 +0.0484、見える差） | -4.53% / -2.71% / -1.99%、BD-PSNR +0.0586 dB | 3 / 10 / 5 | +0.0314 dB |

R2・R3（GMの得。kはO3の、同じ容器の曲線）：

| 比べ | 同じサイズでの差（18点） | 平均の曲線のBD-rate PSNR / SSIM / LPIPS |
|---|---|---|
| GM ＋ stack vs O3 ＋ stack（R2） | +0.0234 ± 0.0118 dB（13/18が正、drop-oneの最小 +0.0164） | -2.07% / -1.28% / -1.19%、BD-PSNR +0.0262 dB |
| GM vs O3（元の容器どうし。E053の読み） | +0.0343 ± 0.0130 dB（14/18が正、drop-oneの最小 +0.0263、見える差） | -2.61% / -2.54% / -2.66%、BD-PSNR +0.0354 dB |
| R3：R2 − 元の容器どうし（点ごと） | -0.0109 ± 0.0049 dB（4/18が正） | — |
| 参考：GM ＋ stack vs O3（元の容器） | +0.0869 ± 0.0128 dB（18/18が正、drop-oneの最小 +0.0792、見える差） | -7.03% / -5.18% / -4.60%、BD-PSNR +0.0944 dB |

R1の内訳（記述。結果を見た後に足した読み）：sideは寄せ ＋ E057の座標 ＋ E056のmaskの容器、ReCo-Pはstack vs side：

| 部分 | O3 | GM | GM − O3（点ごと） |
|---|---|---|---|
| side vs 元の容器（kは元の容器の曲線） | +0.0409 ± 0.0047 dB（18/18が正、drop-oneの最小 +0.0388、見える差） | +0.0216 ± 0.0019 dB（18/18が正、drop-oneの最小 +0.0205、見える差） | -0.0193 ± 0.0044 dB（3/18が正） |
| stack vs side（ReCo-P。kはsideの曲線） | +0.0225 ± 0.0029 dB（18/18が正、drop-oneの最小 +0.0209、見える差） | +0.0303 ± 0.0046 dB（18/18が正、drop-oneの最小 +0.0264、見える差） | +0.0077 ± 0.0047 dB（12/18が正） |

点ごと（記述）：

| シーン | seed | λ | R2 | E053の読み | R3 | side vs 元の容器：O3 / GM |
|---|---|---|---|---|---|---|
| counter | 0 | 0.0006 | +0.0088 | +0.0077 | +0.0011 | +0.0170 / +0.0188 |
| counter | 0 | 0.002 | +0.0439 | +0.0443 | -0.0004 | +0.0283 / +0.0169 |
| counter | 0 | 0.008 | +0.1426 | +0.1712 | -0.0286 | +0.0440 / +0.0139 |
| counter | 1 | 0.0006 | +0.0095 | +0.0151 | -0.0056 | +0.0190 / +0.0079 |
| counter | 1 | 0.002 | +0.0453 | +0.0605 | -0.0152 | +0.0294 / +0.0222 |
| counter | 1 | 0.008 | +0.0060 | +0.0106 | -0.0046 | +0.0398 / +0.0298 |
| kitchen | 0 | 0.0006 | -0.0203 | -0.0043 | -0.0160 | +0.0110 / +0.0096 |
| kitchen | 0 | 0.002 | -0.0246 | -0.0198 | -0.0048 | +0.0334 / +0.0255 |
| kitchen | 0 | 0.008 | +0.1386 | +0.1621 | -0.0235 | +0.0688 / +0.0199 |
| kitchen | 1 | 0.0006 | +0.0006 | -0.0187 | +0.0193 | +0.0163 / +0.0178 |
| kitchen | 1 | 0.002 | +0.0541 | +0.0629 | -0.0088 | +0.0288 / +0.0289 |
| kitchen | 1 | 0.008 | -0.0377 | +0.0026 | -0.0402 | +0.0579 / +0.0198 |
| bonsai | 0 | 0.0006 | +0.0199 | +0.0013 | +0.0186 | +0.0393 / +0.0274 |
| bonsai | 0 | 0.002 | +0.0339 | -0.0003 | +0.0342 | +0.0510 / +0.0137 |
| bonsai | 0 | 0.008 | +0.0253 | +0.0622 | -0.0369 | +0.0765 / +0.0234 |
| bonsai | 1 | 0.0006 | -0.0184 | +0.0034 | -0.0219 | +0.0457 / +0.0394 |
| bonsai | 1 | 0.002 | -0.0269 | +0.0082 | -0.0350 | +0.0700 / +0.0226 |
| bonsai | 1 | 0.008 | +0.0212 | +0.0488 | -0.0276 | +0.0597 / +0.0304 |

- E053の読みの大きい2点（counter seed 0 λ0.008, kitchen seed 0 λ0.008）を除いた平均（記述）：R2 +0.0088 dB、E053の読み +0.0178 dB

streamごとのバイトの差（stack − 元の容器、18本の平均、KB）：

| 系 | feat | offset | gaussian_scaling | position_scaling | anchor_latent | offset_mask | geom | mask_head | ファイル全体 |
|---|---|---|---|---|---|---|---|---|---|
| O3 | +14.5 | +7.6 | -4.7 | +0.0 | -0.0 | -14.3 | -88.2 | +1.6 | -84.1 |
| GM | +20.6 | -2.7 | -4.5 | +0.9 | +6.4 | -14.5 | -66.2 | +1.8 | -58.8 |

- H66の条件：R2の見える差 ×、BD-rate PSNR < 0 ○、SSIM ≤ 0 ○、LPIPS ≤ 0 ○、36本の確認 ○ → **不成立**（規則の自動の当てはめ。判定は結論に書く）
<!-- results:end -->
