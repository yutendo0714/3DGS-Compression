# E023：Orbit-Tを、開発に使っていないシーンで評価する（float版、9シーン）

- 作成：2026-11-17 15:59（目的・仮説・判定基準は結果を見る前に固定） / 状態：完了（54 runは2026-11-21 23:36に揃った。結論は下）
- W&B：group `E023`
- 位置付け：
  - [E021](E021_orbit_gl.md)の分岐は「一般の線形ゲージも、KLTからの開始も、Orbit-Tを改善しない」。O3（Orbit-T）を方法のまま、O3をより多くのシーンで評価する。
  - これまでのO3 vs O0（float版、PSNRのBD-rate）：
    - playroom −14.1%（[E012](E012_orbit_training_replicates.md)、3 seed）
    - drjohnson −15.9%、room −8.4%、garden −5.9%（[E013](E013_orbit_g3.md)、2 seed）
  - この4シーンは、方法を作る間に使った（以下、開発シーン）。方法を選んだシーンでの数字は、ほかのシーンでの得を大きめに見せうる。
  - 整数版（[E019](E019_orbit_int.md)）では、roomで得が残り、playroomの差はPSNRのseedの揺れの中だった。
    - 整数版の全シーンでの評価（Phase 3）の前に、方法がシーンに一般化するかを、float版で確かめる。整数版への移植とF2（崩壊しないQAT）からは切り離す。
  - [E022](E022_reco_steps.md)（ReCo-S）が通った場合、ReCo-Sの系は別のノート（そのとき次に空いている番号。E024とE025は、ReCoの余地の調査に使った）で同じシーンに足す。基準にはE023のO3を使う。

## 方法

- 系（E013と同じ設定）：
  - **O0**：公式float（`--variant float`）
  - **O3**：Orbit-T（`--variant orbit`、`model.orbit_rotation=true model.orbit_channel_steps=true`）
- シーン：開発に使っていない9シーン。
  - mipnerf360：bicycle、bonsai、counter、flowers、kitchen、stump、treehill（7）
  - tandt：train、truck（2）
  - deep_blendingは、2シーンとも開発シーンなので入らない。
- レート：
  - mipnerf360：λ = 0.0006、0.002、0.008（E013と同じ）
  - tandt：λ = 0.001、0.004、0.016（deep_blendingと同じ。E001の5点のうち1・3・5番目）
- seed 0だけ。新規は54 run。
- 新しいハイパーパラメータはない。
- 投入：[`gsclab.pool`](../../src/gsclab/pool.py)（tmux `e023`）。
  - ジョブのファイルは`scripts/train/E023.jobs.jsonl`（[`scripts/train/jobs_E023.py`](../../scripts/train/jobs_E023.py)が書く）。
  - 大きなシーンは、1本で11〜15 GBを使う（W&Bのシステム記録の、E001の単独のrunのピーク）。3本並べると、GPUのメモリがあふれる。
  - プールは、runごとに見積もったピークを予約して、予約の合計が21.5 GB以内のときだけ次を始める。
  - E022の3つのキューは、それぞれの終わりの行が出るまで、6.5 GBと1つの枠を持つ。終わったキューの枠から、E023が使う。
  - 小さなシーンと大きなシーンを交互に並べ、各シーンの中では中央のλから、同じλのO0とO3を続けて走らせる。

## 評価と判定基準（事前固定）

- 各runは、E013と同じく、実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPSで測る。
- **データセットの平均曲線**：
  - 各λで、そのデータセットの開発に使っていないシーンについて、サイズとPSNR・SSIM・LPIPSを平均する。
  - O3とO0の平均曲線どうしのBD-rateを求める（PCHIP、共通区間）。
  - 論文の表と同じ平均の取り方で、1つのシーンの平らな曲線に引きずられにくい（E001では、stumpのシーン別のBD-rateが+43%まで揺れた）。
- **H23-M**：mipnerf360（7シーン）の平均曲線で、次の3つをすべて満たす。
  - PSNRのBD-rateが−5%以下
  - SSIMのBD-rateが0以下
  - LPIPSのBD-rateが0以下
- **H23-T**：tandt（2シーン）の平均曲線で、同じ3つ。
- −5%は、研究計画のGo基準（同PSNRで実全体レート −5%）。
- それぞれ、そのデータセットの全runが揃った時点で判定する。
- 外れ値は除外しない。失敗したrunは、同じ設定（同じseed）でやり直す。

判定：

- 両方成立 → 「Orbit-Tは、開発に使っていないシーンでも、両方のデータセットでGo基準を満たす」と記録する。次は、整数版の全シーンでの評価（Phase 3）を、別のノートで設計する。
- 片方だけ成立 → 「Orbit-Tの改善はデータセットに限られる」と記録する。
  - 研究計画のとおり、シーン限定の改善はシーン限定として報告する。
  - 満たさないデータセットを、シーンごとに調べてから、Phase 3を設計する。
- どちらも不成立だが、両方とも「PSNR ≤ −2%、SSIM・LPIPS ≤ 0」 → 「開発に使っていないシーンでは、小さい改善」と記録する。シーンごとの差を調べる。
- それ以外 → 「Orbit-Tの得は、開発に使っていないシーンへ持ち越されない」と記録する。シーンごとに、曲線の形とstreamを調べる。

記述（判定に使わない）：

- 平均曲線のBD-rateの、シーンのブートストラップによる5〜95パーセンタイル。
  - そのデータセットのシーンを復元抽出する。2000回。
  - 乱数は、mipnerf360がseed 0、tandtがseed 1。tandtは2シーンなので、幅は粗い。
- シーンごとのBD-rate、同じλでのサイズとPSNRの差。
- 開発シーン（E012・E013、seedの平均）も入れた、全13シーンのデータセットごとの平均曲線のBD-rate。
- 全O3 runの`decode_check`、streamの割合。

## 結論（2026-11-22 06:39）

- **判定：H23-M・H23-Tとも不成立 → 事前規則の分岐「Orbit-Tの得は、開発に使っていないシーンへ持ち越されない」**。シーンごとに、曲線の形とstreamを調べた（下）。
  - データセットの平均曲線のBD-rate（O3 vs O0）：

    | データセット | PSNR（シーンのブートストラップ5〜95%） | SSIM | LPIPS |
    |---|---|---|---|
    | mipnerf360（7シーン） | −0.06%（−3.94% 〜 +5.10%） | −2.68%（−4.68% 〜 −0.68%） | −3.07%（−5.07% 〜 −1.55%） |
    | tandt（2シーン） | +1.54%（−0.35% 〜 +11.67%） | −3.72%（−4.87% 〜 −3.53%） | −3.45%（−3.98% 〜 −3.38%） |

  - 両方とも「PSNR ≤ −2%」を満たさないので、「小さい改善」の分岐でもない。
  - 54 runとも完走し、O3の27 runすべてで`decode_check`がOK（2026-11-22に確認）。
  - W&Bのリンクは、`docs/experiments/runs.jsonl`の各runにある（E023の54行）。
  - W&B（各セルは O0 / O3 のrun、URLは `https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/<id>`）：

    | シーン | λ（高） | λ（中） | λ（低） |
    |---|---|---|---|
    | bicycle | [t5dcxyu9](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/t5dcxyu9) / [hend94z5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hend94z5) | [gjd7x8nk](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gjd7x8nk) / [xra9f9sb](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/xra9f9sb) | [6si3a115](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6si3a115) / [nroye4xc](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nroye4xc) |
    | bonsai | [6rno3xpg](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6rno3xpg) / [rada4c2u](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rada4c2u) | [lp04nbam](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lp04nbam) / [0b8578uc](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0b8578uc) | [lr2s2u4l](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lr2s2u4l) / [de69qkl4](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/de69qkl4) |
    | counter | [6xta6nqd](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6xta6nqd) / [5kk9r8fj](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5kk9r8fj) | [6k99a8d0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6k99a8d0) / [o57xvr06](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/o57xvr06) | [jygjggde](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/jygjggde) / [ip1pamse](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ip1pamse) |
    | flowers | [p84yz2pm](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/p84yz2pm) / [nwiou1vg](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nwiou1vg) | [axga3y8v](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/axga3y8v) / [ux7pb176](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ux7pb176) | [ekcp4ow0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ekcp4ow0) / [ft71r1as](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ft71r1as) |
    | kitchen | [gonviyki](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gonviyki) / [ozq9zxgo](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ozq9zxgo) | [qd5psbmk](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qd5psbmk) / [fekopod8](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fekopod8) | [a2iap1eb](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/a2iap1eb) / [n55rsq8x](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/n55rsq8x) |
    | stump | [5q66xdnn](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5q66xdnn) / [crfvaw3e](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/crfvaw3e) | [cxzakozr](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/cxzakozr) / [d3qd6587](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/d3qd6587) | [yzwnr6jl](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/yzwnr6jl) / [i6gjikj0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/i6gjikj0) |
    | treehill | [pnly4kkk](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pnly4kkk) / [2wd98l2s](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2wd98l2s) | [kokt4gt0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kokt4gt0) / [22i8ogk2](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/22i8ogk2) | [8dhhy2gx](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8dhhy2gx) / [yihmf4q4](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/yihmf4q4) |
    | train | [ryegu4e5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ryegu4e5) / [0dttj7ze](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0dttj7ze) | [cckwwf7i](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/cckwwf7i) / [s1p5s5ov](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/s1p5s5ov) | [jhc04d4a](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/jhc04d4a) / [f68awdjp](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/f68awdjp) |
    | truck | [71zsb61o](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/71zsb61o) / [y2gt1jsh](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/y2gt1jsh) | [35vszaxl](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/35vszaxl) / [1woih1b5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1woih1b5) | [2bc3t6mi](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2bc3t6mi) / [g3pc9uys](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/g3pc9uys) |
- 記述（判定に使わない）：
  - O3は、ほぼすべての点で公式より小さい（27点中26点。サイズの平均−2.11%、中央値−1.98%）。PSNRの差は、ほとんど±0.1 dB以内（平均−0.012 dB、中央値+0.009 dB）。例外はcounterのλ0.008（−0.487 dB、上の途中の観察）。
  - シーンごとのPSNRのBD-rateが大きく揺れる（flowers +141%、treehill +19.5%、stump −8.9%）のは、高レート側の曲線が平らなため。O0の高レート側の傾きは、treehill 0.03、train 0.02、flowers 0.11、stump 0.13 dB / ln サイズ（roomは約1）。傾き0.03では、0.01 dBの差がサイズの約33%に当たる。
  - 得の出どころ（O3 vs O0のstreamのバイトの差、ファイル全体に対する%、3つのλの平均）：

    | シーン | 特徴 | latent | offset | そのほか |
    |---|---|---|---|---|
    | bicycle | +0.51 | −2.54 | +0.02 | +0.68 |
    | bonsai | −0.40 | −2.59 | +0.02 | +0.35 |
    | counter | −2.90 | −1.28 | +0.18 | +0.45 |
    | flowers | −0.53 | −1.74 | +0.02 | +0.06 |
    | kitchen | +0.01 | −2.59 | +0.15 | +0.48 |
    | stump | −2.61 | −1.20 | +0.33 | +0.69 |
    | treehill | +0.83 | −2.67 | +0.01 | +0.40 |
    | train | +0.45 | −1.95 | +0.15 | −0.28 |
    | truck | +0.78 | −2.40 | −0.08 | +0.12 |

    - 開発に使っていないシーンでの節約は、主にanchorのlatentから来る（9シーンすべてで−1.2〜−2.7%）。
    - 開発に使ったシーンで得の中心だった特徴のstream（チャネルごとのステップの割り当て、E020）は、counterとstumpでは約−2.7%減ったが、ほかのシーンではほとんど減らないか、少し増えた。
  - 開発に使ったシーンも入れた平均曲線のBD-rate（PSNR）：mipnerf360（9シーン）−1.45%、deep_blending（2シーン）−15.38%、tandt +1.54%。
- 次：
  - 事前の分岐どおり、整数版の全シーンでの評価（Phase 3）には進まない。
  - Orbit-Tを方法として残すかは、ここまでの記述（同じ画質で約2%小さく、SSIM・LPIPSは約3%良い）を、研究計画の基準と照らして別に判断する。開発に使ったシーンだけの大きな得（−6〜−16%）は、シーンを選んだ結果と考えるべきである。

## 途中の観察（記述、判定には使わない）

- 2026-11-18 23:02　counterの6 runがそろった（シーンのBD-rateはO3 vs O0でPSNR +9.35%、SSIM +1.42%、LPIPS +0.09%）。
  - ほとんどはλ0.008の1点から来る：O3はサイズ−4.99%で、PSNRは−0.487 dB。ほかの2点は、λ0.002で−2.80%・−0.047 dB、λ0.0006で−2.84%・+0.057 dB。
  - λ0.008の低下は、一部の視点ではなく全体に広がっている（30視点中23視点で−0.3 dB未満、中央値−0.42 dB）。
  - 崩れの印はない：latentの4チャネルはすべて生きている（10〜28 KB）。学んだチャネルごとのステップの範囲（ln a：−1.86〜+0.91）は、roomのO3（−1.62〜+1.01）と同じ程度。O3は全体の特徴のステップをO0より粗くし（ln s0 0.40対0.59）、特徴のstreamは10%小さい（414 KB対462 KB）。
  - 1 seedなので、揺れとの区別はできない。事前規則どおり、除外せずにデータセットの平均で判定する。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.heldout` が自動生成）

#### mipnerf360（開発に使っていない7シーン、seed 0、完了 42/42）

| シーン | λ | O0：PSNR / SSIM / LPIPS / MB | O3：PSNR / SSIM / LPIPS / MB | サイズ O3/O0 − 1 | ΔPSNR dB |
|---|---|---|---|---|---|
| bicycle | 0.0006 | 24.994 / 0.7290 / 0.2922 / 10.007 | 25.094 / 0.7322 / 0.2921 / 10.098 | +0.90% | +0.100 |
| bicycle | 0.002 | 24.742 / 0.6954 / 0.3442 / 4.293 | 24.679 / 0.6930 / 0.3472 / 4.208 | -1.98% | -0.064 |
| bicycle | 0.008 | 23.560 / 0.5780 / 0.4550 / 1.113 | 23.618 / 0.5835 / 0.4500 / 1.081 | -2.93% | +0.058 |
| bonsai | 0.0006 | 32.991 / 0.9466 / 0.1871 / 5.016 | 33.015 / 0.9468 / 0.1870 / 4.875 | -2.81% | +0.025 |
| bonsai | 0.002 | 32.343 / 0.9363 / 0.2072 / 2.582 | 32.349 / 0.9369 / 0.2059 / 2.509 | -2.82% | +0.006 |
| bonsai | 0.008 | 30.434 / 0.9014 / 0.2647 / 0.972 | 30.413 / 0.9014 / 0.2634 / 0.950 | -2.22% | -0.022 |
| counter | 0.0006 | 29.777 / 0.9149 / 0.1932 / 5.743 | 29.834 / 0.9154 / 0.1921 / 5.580 | -2.84% | +0.057 |
| counter | 0.002 | 29.459 / 0.9023 / 0.2180 / 3.200 | 29.412 / 0.9020 / 0.2186 / 3.110 | -2.80% | -0.047 |
| counter | 0.008 | 28.254 / 0.8608 / 0.2861 / 1.149 | 27.766 / 0.8505 / 0.2946 / 1.092 | -4.99% | -0.487 |
| flowers | 0.0006 | 21.381 / 0.5799 / 0.3787 / 10.370 | 21.326 / 0.5752 / 0.3831 / 10.212 | -1.53% | -0.054 |
| flowers | 0.002 | 21.299 / 0.5687 / 0.4025 / 4.967 | 21.335 / 0.5692 / 0.4015 / 4.929 | -0.77% | +0.037 |
| flowers | 0.008 | 20.894 / 0.5169 / 0.4629 / 1.665 | 20.910 / 0.5182 / 0.4611 / 1.595 | -4.23% | +0.016 |
| kitchen | 0.0006 | 31.779 / 0.9280 / 0.1276 / 6.108 | 31.788 / 0.9283 / 0.1275 / 5.985 | -2.02% | +0.009 |
| kitchen | 0.002 | 31.166 / 0.9172 / 0.1493 / 3.034 | 31.180 / 0.9178 / 0.1483 / 2.955 | -2.60% | +0.014 |
| kitchen | 0.008 | 29.408 / 0.8795 / 0.2218 / 0.990 | 29.370 / 0.8797 / 0.2207 / 0.978 | -1.21% | -0.038 |
| stump | 0.0006 | 26.694 / 0.7590 / 0.2789 / 8.945 | 26.717 / 0.7591 / 0.2791 / 8.799 | -1.63% | +0.023 |
| stump | 0.002 | 26.603 / 0.7490 / 0.3073 / 4.512 | 26.626 / 0.7497 / 0.3062 / 4.447 | -1.43% | +0.023 |
| stump | 0.008 | 25.507 / 0.6682 / 0.4094 / 1.257 | 25.579 / 0.6737 / 0.4033 / 1.190 | -5.30% | +0.072 |
| treehill | 0.0006 | 23.202 / 0.6421 / 0.3618 / 11.198 | 23.203 / 0.6393 / 0.3656 / 11.081 | -1.05% | +0.000 |
| treehill | 0.002 | 23.177 / 0.6330 / 0.3928 / 5.097 | 23.156 / 0.6332 / 0.3925 / 5.042 | -1.08% | -0.021 |
| treehill | 0.008 | 22.813 / 0.5769 / 0.4779 / 1.390 | 22.713 / 0.5772 / 0.4756 / 1.360 | -2.18% | -0.100 |

シーンごとのBD-rate（O3 vs O0、記述。曲線が平らなシーンでは大きく揺れる）：

| シーン | PSNR | SSIM | LPIPS |
|---|---|---|---|
| bicycle | +7.72% | +1.22% | -0.37% |
| bonsai | -2.63% | -4.35% | -5.75% |
| counter | +9.35% | +1.42% | +0.09% |
| flowers | +140.81% | -5.91% | -6.00% |
| kitchen | -2.78% | -4.64% | -4.46% |
| stump | -8.87% | -7.14% | -5.81% |
| treehill | +19.49% | -3.56% | -3.67% |

平均曲線のBD-rate（O3 vs O0。括弧はシーンのブートストラップの5〜95%、記述）：

| PSNR | SSIM | LPIPS |
|---|---|---|
| -0.06%（-3.94% 〜 +5.10%） | -2.68%（-4.68% 〜 -0.68%） | -3.07%（-5.07% 〜 -1.55%） |

#### tandt（開発に使っていない2シーン、seed 0、完了 12/12）

| シーン | λ | O0：PSNR / SSIM / LPIPS / MB | O3：PSNR / SSIM / LPIPS / MB | サイズ O3/O0 − 1 | ΔPSNR dB |
|---|---|---|---|---|---|
| train | 0.001 | 22.696 / 0.8254 / 0.2108 / 4.865 | 22.672 / 0.8209 / 0.2151 / 4.829 | -0.75% | -0.024 |
| train | 0.004 | 22.681 / 0.8134 / 0.2345 / 2.659 | 22.604 / 0.8137 / 0.2347 / 2.580 | -2.95% | -0.077 |
| train | 0.016 | 22.009 / 0.7728 / 0.2910 / 1.032 | 22.133 / 0.7747 / 0.2906 / 1.019 | -1.20% | +0.124 |
| truck | 0.001 | 26.133 / 0.8873 / 0.1476 / 5.283 | 26.172 / 0.8878 / 0.1475 / 5.201 | -1.55% | +0.039 |
| truck | 0.004 | 25.810 / 0.8740 / 0.1788 / 2.377 | 25.803 / 0.8745 / 0.1775 / 2.345 | -1.36% | -0.007 |
| truck | 0.016 | 24.898 / 0.8366 / 0.2460 / 0.874 | 24.916 / 0.8379 / 0.2439 / 0.858 | -1.80% | +0.019 |

シーンごとのBD-rate（O3 vs O0、記述。曲線が平らなシーンでは大きく揺れる）：

| シーン | PSNR | SSIM | LPIPS |
|---|---|---|---|
| train | +11.67% | -4.87% | -3.38% |
| truck | -0.35% | -3.53% | -3.98% |

平均曲線のBD-rate（O3 vs O0。括弧はシーンのブートストラップの5〜95%、記述）：

| PSNR | SSIM | LPIPS |
|---|---|---|
| +1.54%（-0.35% 〜 +11.67%） | -3.72%（-4.87% 〜 -3.53%） | -3.45%（-3.98% 〜 -3.38%） |

- H23-M（mipnerf360の平均曲線：PSNR BD ≤ −5%、SSIM・LPIPS ≤ 0）：不成立
- H23-T（tandtの平均曲線：PSNR BD ≤ −5%、SSIM・LPIPS ≤ 0）：不成立
- 判定：**Orbit-Tの得は、開発に使っていないシーンへ持ち越されない** → シーンごとに、曲線の形とstreamを調べる

記述（判定に使わない）：開発に使ったシーン（E012・E013、seedの平均）も入れた、データセットの平均曲線のBD-rate（O3 vs O0）

| データセット | シーン | PSNR | SSIM | LPIPS |
|---|---|---|---|---|
| mipnerf360 | 9（開発 2） | -1.45% | -3.60% | -3.90% |
| tandt | 2（開発 0） | +1.54% | -3.72% | -3.45% |
| deep_blending | 2（開発 2） | -15.38% | -10.77% | -8.20% |

<!-- results:end -->
