# E058：送るネットワークの重みを、学習率を下げきる段（E052のA）の中で量子化する（8ビット・4ビット）

- 作成：2026-12-04 04:37（目的・方法・判定基準は、この実験の結果を見る前に固定） / 状態：事前登録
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

## 結論

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.qnet` が自動生成。比べる相手はE053のO3 ＋ A）

runの数：QN8 9/18、QN4 0/18

#### QN8（8ビット）

| シーン | λ | seed | O3 ＋ A：PSNR / MB | この系：PSNR / MB | PSNRの差 | サイズの差 | ネットワーク（KB） | 同じサイズでの差 dB | W&B |
|---|---|---|---|---|---|---|---|---|---|
| counter | 0.002 | 0 | 29.804 / 3.158 | 29.751 / 3.171 | -0.053 | +0.42% | 53.3 → 29.1 | -0.057 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/u77u2rxw) |
| counter | 0.002 | 1 | 29.797 / 3.139 | 29.799 / 3.141 | +0.002 | +0.05% | 53.3 → 29.1 | +0.002 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/w4muq921) |
| kitchen | 0.002 | 0 | 31.544 / 3.011 | 31.504 / 3.003 | -0.040 | -0.24% | 53.3 → 29.1 | -0.037 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/xfurtozm) |
| kitchen | 0.002 | 1 | 31.495 / 3.002 | 31.464 / 3.019 | -0.031 | +0.57% | 53.3 → 29.1 | -0.038 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3389oltx) |
| bonsai | 0.002 | 0 | 32.938 / 2.559 | 32.847 / 2.553 | -0.091 | -0.21% | 53.3 → 29.1 | -0.087 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gr0qw64g) |
| bonsai | 0.002 | 1 | 32.950 / 2.555 | 32.882 / 2.556 | -0.068 | +0.03% | 53.3 → 29.1 | -0.068 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/p8kea1bg) |
| counter | 0.008 | 0 | 28.446 / 1.093 | 28.344 / 1.085 | -0.102 | -0.67% | 53.3 → 29.1 | -0.094 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/uvsr4ozy) |
| counter | 0.008 | 1 | 28.610 / 1.092 | 28.563 / 1.072 | -0.047 | -1.79% | 53.3 → 29.1 | -0.026 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hpvxfjzt) |
| kitchen | 0.008 | 0 | 29.636 / 0.984 | 29.587 / 0.966 | -0.049 | -1.81% | 53.3 → 29.1 | -0.018 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/x1rs2hqt) |

- streamの差の平均（entropy_model / render_mlp / feat / offset / gaussian_scaling / position_scaling / anchor_latent / offset_mask / geom、KB）：-17.6 / -6.5 / +21.1 / +3.2 / +7.4 / +1.2 / -11.5 / +0.0 / +0.0
- H58-8：18本が揃ってから判定する。

#### QN4（4ビット）

| シーン | λ | seed | O3 ＋ A：PSNR / MB | この系：PSNR / MB | PSNRの差 | サイズの差 | ネットワーク（KB） | 同じサイズでの差 dB | W&B |
|---|---|---|---|---|---|---|---|---|---|

- streamの差の平均（entropy_model / render_mlp / feat / offset / gaussian_scaling / position_scaling / anchor_latent / offset_mask / geom、KB）：—
- H58-4：18本が揃ってから判定する。

<!-- results:end -->
