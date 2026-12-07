# E058：送るネットワークの重みを、学習率を下げきる段（E052のA）の中で量子化する（8ビット・4ビット）

- 作成：2026-12-04 04:37（目的・方法・判定基準は、この実験の結果を見る前に固定） / 状態：完了（H58-8・H58-4とも不成立。12-07 09:13）
- 位置付け：
  - [RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §7の候補18。MDLの見方の(a)「送る重みの置き換え」の、共有しない形である。外部の辞書で重みを送らずに済ませる形（E041・E045など）は、合い方の損が送る費用の得を上回った。ここでは、シーンごとの重みのまま、送る費用を下げる。
  - COSAは、確率モデルと描画MLP（すべて`nn.Linear`、O3で26,659個）をfp16で送る。53 KBで、ファイルの1.0%（λ0.0006）〜4.9%（λ0.008）にあたる。
  - 予備の探索（[研究ログ](../research_log/2026-12-04_mask_head.md)、学習なし）では、学習の後に8ビットへ丸めるだけだと損だった（確率モデルはstreamが11〜16%増え、描画MLPは0.05〜0.09 dB下がる）。そこで、量子化を学習に入れる。
  - 学習率を下げきるAの段（[E052](E052_end_of_training.md)、[E053](E053_anneal_all_arms.md)）は2,500回で、O3の得は+0.44 dB。これからの事前登録の手順になりうる（[E054](E054_anneal_recipe.md)）。その段の中で量子化に慣らせば、比べる相手（E053のO3 ＋ A）と、量子化だけが違う組になる。

## 方法

### 系（[`gsclab.models.cosa_orbit_qnet`](../../src/gsclab/models/cosa_orbit_qnet.py)、[`gsclab.models.quantized_networks`](../../src/gsclab/models/quantized_networks.py)）

- 送るネットワークの各`nn.Linear`の重みを、出力の行ごとに対称な整数（b = 8なら−127〜127、b = 4なら−7〜7）とfp16の行のスケールで送る（s = 行の最大の絶対値 / (2^(b−1) − 1)をfp16に丸める）。バイアスとcodingのスケールはfp16のまま。b = 16はCOSAのfp16の符号化と、バイト単位で同じ。
- 学習では、順伝播で量子化した重みを使い、逆伝播は量子化を素通しにする（straight-through）。
- O3はcompressのときに、回転とチャネルのステップ（gauge）を、描画MLPの最初の層と特徴の確率モデルの最後の層に畳み込む。そこで、これらの層では、畳み込んだ重みを量子化して戻したものを、学習が使う。学習が見る重みは、復号器が受け取る重みと同じになる（テスト`test_quantised_networks_container_training_view_and_ledger`）。
- 台帳は、ネットワークの実際の大きさを数える（`gsclab.bitstream.ledger`の`coded_parameter_bytes`）。

### 学習（[`gsclab.anneal_run`](../../src/gsclab/anneal_run.py) `--module gsclab.models.cosa_orbit_qnet --extra model.network_bits=b`）

- O3の開発用の18本（E023のseed 0、E039のseed 1。counter・kitchen・bonsai × λ0.0006・0.002・0.008）の`final.pt`から、E052・E053と同じAの段：2,500回、すべての学習率を1/100まで指数で下げる、Adamの状態を引き継ぐ、元のseed、途中の評価なし。
- 系：**QN8**（b = 8）、**QN4**（b = 4）。それぞれ18本、合わせて36本。
- 比べる相手：E053のO3 ＋ A（同じ出発点・同じseed・同じ段で、ネットワークはfp16）。違いは、量子化（学習で見る重みと、送る形）だけである。

### 測り方

- 実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS。台帳と`decode_check`が全runで通ること。

## 判定基準（事前固定。E051からの雑音を見る形）

- **H58-8**（QN8 vs O3 ＋ A）と**H58-4**（QN4 vs O3 ＋ A）：それぞれ、
  - 18点の同じサイズでの対応のある差（kは、O3 ＋ Aの、同じシーン・seedの曲線のその点の傾き）が、平均 > 2 SE、かつ、どの1点を除いても平均 > 0（`two_seeds.noise_aware`）。
  - かつ、3シーン × 2 seedの平均の曲線どうしで、PSNR・SSIM・LPIPSのBD-rateが、どれも0以下（悪くならない）。
- 予想（判定には使わない）：ネットワークが8ビットで約25 KB、4ビットで約37 KB減る。画質が同じなら、BD-rateで約−1.2%・−1.9%、同じサイズで約+0.015・+0.025 dB。Aの段の過程の揺れ（E052：同じ出発点で視点の順だけを変えた差のRMSが0.018 dB）から、18点の平均のSEは約0.006 dBと見込む。
- 記述：同じλでのPSNRの差とサイズの差、streamごとのバイトの差（量子化した確率モデルで、ほかのstreamが増えるか）、BD-PSNR。

## その後の分岐（事前に固定）

- H58-8が成り立つ場合：送るネットワークの8ビットの量子化を、Aの段の標準にする（E054の規則でAの段を手順に入れる場合、その中で量子化する）。
  - H58-4も成り立ち、同じサイズでの差の平均がQN8より大きい場合は、4ビットを標準にする。
  - 次の形の候補：整数の重みのエントロピー符号化、層ごとのビット数、codec30kの学習の初めからの量子化。
- H58-8が成り立たない場合：どこで失ったか（画質か、ほかのstreamか）を記述で分け、記録する。

## 実行

- GPU：tmux `e058`、[`scripts/train/queue_E058.sh`](../../scripts/train/queue_E058.sh)。試運転（[`scripts/train/trial_E058.sh`](../../scripts/train/trial_E058.sh)：b = 16でK = 0が元の`scene.bin`とバイト単位で同じ、b = 8・4でネットワークが小さく台帳と`decode_check`が通る、K = 20で下げきりが報告される）の後、QN8の18本、QN4の18本。1本約15〜20分、合わせて約11時間。
- GPUの順番（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)）：E053の後、E055の前。理由：短い（約11時間）、基準のE053のO3 ＋ Aは揃っている、結果はこれからのすべての系の最後の符号化に効く。E055（約60時間）の設計は変えず、始まりが約11時間遅れる。
- 試運転は、キューを待たずに、手で短いprobeとして先に回す（`TRIAL_GB=4.5`）。
- 集計：[`gsclab.analysis.qnet`](../../src/gsclab/analysis/qnet.py)が、このノートの集計を書く。

## 経過（判定に使わない）

- 2026-12-04 04:38、試運転を手で短いprobeとして入れた。予定の4.5 GBでは、学習のキュー（E037・E043のpart c、合わせて17.4 GBを予約）の横に空きがなかったので、04:49に3.5 GBで入れ直した（E053の試運転のピークは2.6 GB）。04:50に始まった。
- 05:15、試運転が通った（`outputs/E058/_trial`、解像度1/4、counter λ0.002 seed 0から）。
  - b = 16でK = 0：元の`scene.bin`とバイト単位で同じ。
  - ネットワークは53,308 Bから、8ビットで29,144 B、4ビットで16,232 Bになった。台帳と`decode_check`は5つとも通った。
  - 慣らさずに量子化すると（K = 0）、ファイルは8ビットで+8.8%、4ビットで+84%（PSNRも−5.7 dB、解像度1/4の評価）。確率モデルの予測がずれるためである。K = 20では、8ビットで+3.3%、4ビットで+31%まで戻った（解像度1/4の学習なので、画質の値は比べられない）。
  - 05:15にキューを入れた（tmux `e058`）。GPUの順番どおり、E053の後に始まる。
- 12-06 23:23、最初のjob（QN8 counter λ0.002 seed 0）を23:21:16に始めた（7.8 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/u77u2rxw)）。
  - E043のpart cのキューが23:19に終わり、その枠が空いた。E053のキュー（いまはOD）は1本ずつ回るので、このキューのjobはその横で回る。
- 12-07 02:36、01:21:36（QN8 kitchen λ0.008 seed 0の終わり）から止まっていたキューが、02:36:14に次のjob（QN8 kitchen λ0.008 seed 1、9.0 GB）を始めた。
  - 止まっていた間は、E055のO3（7.8 GB、01:01〜02:33）とE053の部分b（OS、7.8〜9.6 GB）が枠を使っていて、9.0 GBの空きがなかった。
  - QN8の18本のうち9本が終わった（QN4の18本はその後）。この後は、E053の部分bのjobと並んで回る。
- 12-07 09:13、QN4の18本が揃った（09:12:11。04:45〜09:12、1本約12〜20分）。18本とも、台帳（成分の合計 = `scene.bin`の実バイト）と`decode_check`が通った。W&Bのリンクは、下の自動の表にある。

## 結論

### H58-8（2026-12-07 04:46。QN8の18本が04:44:50に揃った）

- **判定：H58-8不成立**（事前の規則）。
  - 同じサイズでの差は−0.0457 ± 0.0071 dBで、18本のうち2本だけが正（drop-oneの最小 −0.0489）。
  - 平均の曲線のBD-rateは、PSNR +3.33%、SSIM +0.46%、LPIPS +0.31%。BD-PSNRは−0.0450 dB。
  - 1本ごとの数とW&Bのrunは、下の自動の表にある。
- 事前の分岐（不成立）：どこで失ったかを、記述の数で分ける。
  - 画質：同じλでのPSNRの差は、平均−0.052 dB。λごとに0.0006で−0.051、0.002で−0.047、0.008で−0.059 dBと、λによらない。Aの段の2,500回で8ビットに慣らしても、学習のあとに丸めただけのとき（試運転の描画MLPで−0.05〜−0.09 dB）と同じ大きさの損が残った。
  - サイズ：送るネットワークは予想どおり約24 KB減った（53.3 KB → 29.1 KB）。
    - しかし、ほかのstreamが差し引き+18.6 KB増えた（特徴 +20.7、Gaussのスケール +7.3、offset +2.9、位置のスケール +0.9、anchor latent −13.2 KB）。
    - ファイルは平均−0.41%しか小さくならなかった。量子化した確率モデルが、特徴とGaussのスケールの予測で悪くなったと読める（記述）。
  - 画質の損が、描画MLPの量子化と確率モデルの量子化のどちらから来るかは、このrunでは分けられない（両方を同時に量子化した）。
- QN4（4ビット）の18本は、このあと回る。H58-4は、揃ってから判定する。

### H58-4（2026-12-07 09:13。QN4の18本が09:12:11に揃った）

- **判定：H58-4不成立**（事前の規則）。
  - 同じサイズでの差は−1.719 ± 0.065 dBで、18本すべてが負（drop-oneの最小 −1.743）。
  - 平均の曲線のBD-rateは、PSNR +251.8%、SSIM +96.3%、LPIPS +68.6%。BD-PSNRは−1.700 dB。
- 事前の分岐：H58-8が成り立たないので、4ビットを標準にする分岐は当たらない。どこで失ったかを、記述で分ける。
  - 画質：同じλでのPSNRの差は、平均−1.62 dB（λ0.0006で−1.78、0.002で−1.63、0.008で−1.45 dB）。QN8（−0.05 dB）の約30倍である。2,500回の下げきる段では、4ビットの描画MLPと確率モデルに慣らしきれない。
  - サイズ：送るネットワークは予想どおり約37 KB減った（53.3 KB → 16.2 KB。確率モデル−27.1、描画MLP−10.0 KB）。
    - しかし、ほかのstreamが差し引き+194.5 KB増えた（特徴 +208.8、Gaussのスケール +18.8、位置のスケール +7.0、offset −6.2、anchor latent −33.9 KB）。
    - ファイルは平均+6.8%大きくなった（λ0.0006で+3.2%、0.002で+7.8%、0.008で+9.5%）。
- まとめ（E058）：送るネットワークを、Aの段の中で8ビット・4ビットに量子化する形は、どちらも画質とほかのstreamの損が、ネットワークの減りを上回った。
  - 次の形の候補（成り立つ場合に挙げていたもの：整数の重みのエントロピー符号化、層ごとのビット数、学習の初めからの量子化）は、いまは回さない。8ビットでも、送るネットワークの減り（約24 KB）の半分以上を、ほかのstreamの増え（+18.6 KB）が打ち消した。上限（ネットワークを消しきって、ファイルの1〜5%）に対して、得が小さい。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.qnet` が自動生成。比べる相手はE053のO3 ＋ A）

runの数：QN8 18/18、QN4 18/18

#### QN8（8ビット）

| シーン | λ | seed | O3 ＋ A：PSNR / MB | この系：PSNR / MB | PSNRの差 | サイズの差 | ネットワーク（KB） | 同じサイズでの差 dB | W&B |
|---|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 0 | 30.255 / 5.709 | 30.217 / 5.687 | -0.038 | -0.38% | 53.3 → 29.1 | -0.035 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/muxy2zhw) |
| counter | 0.0006 | 1 | 30.262 / 5.720 | 30.231 / 5.674 | -0.031 | -0.81% | 53.3 → 29.1 | -0.025 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/s5l8qe56) |
| kitchen | 0.0006 | 0 | 32.192 / 6.119 | 32.162 / 6.125 | -0.030 | +0.09% | 53.3 → 29.1 | -0.031 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lvkq0goz) |
| kitchen | 0.0006 | 1 | 32.211 / 6.124 | 32.157 / 6.115 | -0.054 | -0.15% | 53.3 → 29.1 | -0.053 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tnes1cf7) |
| bonsai | 0.0006 | 0 | 33.724 / 4.989 | 33.643 / 4.985 | -0.081 | -0.07% | 53.3 → 29.1 | -0.080 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2ggyibal) |
| bonsai | 0.0006 | 1 | 33.673 / 4.964 | 33.603 / 4.993 | -0.070 | +0.58% | 53.3 → 29.1 | -0.076 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gdp6tuzc) |
| counter | 0.002 | 0 | 29.804 / 3.158 | 29.751 / 3.171 | -0.053 | +0.42% | 53.3 → 29.1 | -0.057 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/u77u2rxw) |
| counter | 0.002 | 1 | 29.797 / 3.139 | 29.799 / 3.141 | +0.002 | +0.05% | 53.3 → 29.1 | +0.002 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/w4muq921) |
| kitchen | 0.002 | 0 | 31.544 / 3.011 | 31.504 / 3.003 | -0.040 | -0.24% | 53.3 → 29.1 | -0.037 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/xfurtozm) |
| kitchen | 0.002 | 1 | 31.495 / 3.002 | 31.464 / 3.019 | -0.031 | +0.57% | 53.3 → 29.1 | -0.038 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3389oltx) |
| bonsai | 0.002 | 0 | 32.938 / 2.559 | 32.847 / 2.553 | -0.091 | -0.21% | 53.3 → 29.1 | -0.087 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gr0qw64g) |
| bonsai | 0.002 | 1 | 32.950 / 2.555 | 32.882 / 2.556 | -0.068 | +0.03% | 53.3 → 29.1 | -0.068 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/p8kea1bg) |
| counter | 0.008 | 0 | 28.446 / 1.093 | 28.344 / 1.085 | -0.102 | -0.67% | 53.3 → 29.1 | -0.094 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/uvsr4ozy) |
| counter | 0.008 | 1 | 28.610 / 1.092 | 28.563 / 1.072 | -0.047 | -1.79% | 53.3 → 29.1 | -0.026 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hpvxfjzt) |
| kitchen | 0.008 | 0 | 29.636 / 0.984 | 29.587 / 0.966 | -0.049 | -1.81% | 53.3 → 29.1 | -0.018 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/x1rs2hqt) |
| kitchen | 0.008 | 1 | 29.789 / 0.970 | 29.778 / 0.957 | -0.012 | -1.35% | 53.3 → 29.1 | +0.009 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3g1vosp7) |
| bonsai | 0.008 | 0 | 30.879 / 0.962 | 30.813 / 0.946 | -0.065 | -1.73% | 53.3 → 29.1 | -0.029 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/us679tmp) |
| bonsai | 0.008 | 1 | 30.908 / 0.967 | 30.831 / 0.968 | -0.077 | +0.06% | 53.3 → 29.1 | -0.078 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sqld91b6) |

- streamの差の平均（entropy_model / render_mlp / feat / offset / gaussian_scaling / position_scaling / anchor_latent / offset_mask / geom、KB）：-17.6 / -6.5 / +20.7 / +2.9 / +7.3 / +0.9 / -13.2 / +0.0 / +0.0
- **H58-8：不成立**（同じサイズでの差 -0.0457 ± 0.0071 dB、2/18が正、drop-oneの最小 -0.0489、雑音を見る条件：満たさない。平均の曲線のBD-rate：PSNR +3.33%、SSIM +0.46%、LPIPS +0.31%。BD-PSNR -0.0450 dB）

#### QN4（4ビット）

| シーン | λ | seed | O3 ＋ A：PSNR / MB | この系：PSNR / MB | PSNRの差 | サイズの差 | ネットワーク（KB） | 同じサイズでの差 dB | W&B |
|---|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 0 | 30.255 / 5.709 | 28.462 / 5.640 | -1.793 | -1.21% | 53.3 → 16.2 | -1.784 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/upngxshk) |
| counter | 0.0006 | 1 | 30.262 / 5.720 | 28.536 / 5.673 | -1.726 | -0.83% | 53.3 → 16.2 | -1.719 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8oadft3k) |
| kitchen | 0.0006 | 0 | 32.192 / 6.119 | 30.768 / 6.209 | -1.424 | +1.47% | 53.3 → 16.2 | -1.437 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2473e763) |
| kitchen | 0.0006 | 1 | 32.211 / 6.124 | 30.498 / 6.143 | -1.713 | +0.31% | 53.3 → 16.2 | -1.716 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/45fpvwre) |
| bonsai | 0.0006 | 0 | 33.724 / 4.989 | 31.749 / 5.406 | -1.975 | +8.36% | 53.3 → 16.2 | -2.070 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zimqg6np) |
| bonsai | 0.0006 | 1 | 33.673 / 4.964 | 31.651 / 5.504 | -2.023 | +10.87% | 53.3 → 16.2 | -2.135 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/82n1yqmz) |
| counter | 0.002 | 0 | 29.804 / 3.158 | 28.004 / 3.211 | -1.800 | +1.68% | 53.3 → 16.2 | -1.817 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/g4iqycic) |
| counter | 0.002 | 1 | 29.797 / 3.139 | 28.229 / 3.264 | -1.568 | +3.99% | 53.3 → 16.2 | -1.605 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pdbd653l) |
| kitchen | 0.002 | 0 | 31.544 / 3.011 | 30.173 / 3.333 | -1.372 | +10.71% | 53.3 → 16.2 | -1.505 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ahbbhf2g) |
| kitchen | 0.002 | 1 | 31.495 / 3.002 | 30.257 / 3.272 | -1.239 | +9.00% | 53.3 → 16.2 | -1.347 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/evojzhx8) |
| bonsai | 0.002 | 0 | 32.938 / 2.559 | 31.003 / 2.845 | -1.935 | +11.20% | 53.3 → 16.2 | -2.110 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3sxvfu8f) |
| bonsai | 0.002 | 1 | 32.950 / 2.555 | 31.076 / 2.810 | -1.874 | +9.97% | 53.3 → 16.2 | -2.026 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wpx3farj) |
| counter | 0.008 | 0 | 28.446 / 1.093 | 27.185 / 1.150 | -1.261 | +5.26% | 53.3 → 16.2 | -1.326 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/uf0mfi9b) |
| counter | 0.008 | 1 | 28.610 / 1.092 | 26.726 / 1.181 | -1.883 | +8.17% | 53.3 → 16.2 | -1.972 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ln7ddnek) |
| kitchen | 0.008 | 0 | 29.636 / 0.984 | 28.257 / 1.068 | -1.378 | +8.55% | 53.3 → 16.2 | -1.518 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/o0rmv8yt) |
| kitchen | 0.008 | 1 | 29.789 / 0.970 | 28.603 / 1.051 | -1.186 | +8.35% | 53.3 → 16.2 | -1.307 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/y9apqlzp) |
| bonsai | 0.008 | 0 | 30.879 / 0.962 | 29.275 / 1.081 | -1.604 | +12.29% | 53.3 → 16.2 | -1.848 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ms56p8lu) |
| bonsai | 0.008 | 1 | 30.908 / 0.967 | 29.494 / 1.109 | -1.415 | +14.64% | 53.3 → 16.2 | -1.702 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/b29vau1b) |

- streamの差の平均（entropy_model / render_mlp / feat / offset / gaussian_scaling / position_scaling / anchor_latent / offset_mask / geom、KB）：-27.1 / -10.0 / +208.8 / -6.2 / +18.8 / +7.0 / -33.9 / +0.0 / +0.0
- **H58-4：不成立**（同じサイズでの差 -1.7191 ± 0.0646 dB、0/18が正、drop-oneの最小 -1.7434、雑音を見る条件：満たさない。平均の曲線のBD-rate：PSNR +251.78%、SSIM +96.33%、LPIPS +68.62%。BD-PSNR -1.6999 dB）

<!-- results:end -->
