# E059：セルに1つだけのanchorを、セルの中心へ動かしてoffsetで補い、座標の細かいレベルを送らない（学習なし）

- 作成：2026-12-04 06:33（目的・方法・判定基準は、判定に使うrunの結果を見る前に固定） / 状態：完了（2026-12-06 03:10。H59成立）
- 位置付け：
  - [RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §7の候補19（anchorの格子を粗くする）の、学習しない形。下からの分析（座標のビットの60%は細かい3レベルにあり、1つだけの子の位置は予測できない）から来た。
  - [E056](E056_mask_head.md)（maskの符号化）・[E057](E057_geom_context.md)（座標の文脈）と重ねる、符号化の部品である。ただし、この実験だけは表現が少し変わる（anchorが動き、offsetの量子化の丸めが変わる）ので、画質も測る。
- 予備の探索（[研究ログ](../research_log/2026-12-04_mask_head.md)、scratchpad。判定に使わない）：
  - O3のseed 0の3本（counter λ0.002・kitchen λ0.008・bonsai λ0.0006）で、理想の長さで見積もり、テスト視点を描画した。
  - 一番細かいレベルを捨ててoffsetを補うと、PSNRは±0.003 dB以内で、ファイルが1.0〜1.9%減った。補わないと0.4〜0.95 dB下がった。2レベル捨てると、runによって良くも悪くもなった（−0.4〜−2.3%）。
  - 実装の確認：seed 0のcounter λ0.002で、L = 1の実際の符号化が3,043,986 B（E056＋E057だけのとき3,081,416 Bに対して−1.21%、元のO3に対して−2.13%）、PSNR +0.0025 dB（PSNRとSSIMだけで評価）、復号した値はすべて一致した。

## 方法

### 符号化（[`gsclab.snapcoder`](../../src/gsclab/snapcoder.py)、[`gsclab.models.context_octree`](../../src/gsclab/models/context_octree.py)の`snap`と形2）

- L（0・1・2）を決め、anchorの整数の座標を2^Lで割ったセルを作る。セルに1つだけのanchorは、セルの中心（各軸で cell × 2^L + (2^L − 1)/2、細かいvoxelの単位）へ動かす。2つ以上のセルのanchorは、そのまま。
- 動かしたanchorのoffsetを補う：offset' = offset − δ / position scaling（学習した値で）。量子化の前のneural Gaussianの位置は変わらない。
- 座標のstream（形2）：L、セルの座標（E057の文脈つきの八分木）、セルごとの「1つだけか」のフラグ（面で接するセルの数ごとの確率、7個をfp16で送る）、2つ以上のセルの下のLレベルの占有（レベルとビットごとの確率、fp16で送る）。
- 復号器は、セルに1つだけのanchorを中心に置く（座標は浮動小数）。anchorの並びはCOSAと同じなので、ほかのstreamの並びは変わらない。
- ほかの部分は、E056（maskの符号化）・E057と同じ`gsclab.models.cosa_orbit_side`。L = 0は、E056＋E057だけの符号化（表現は元のrunと同じ）である。

### 測り方（[`gsclab.snap_recode`](../../src/gsclab/snap_recode.py)）

- 学習済みのrunの`checkpoints/final.pt`（ヘッダの距離のスケールは`scene.bin`から）を、L = 0・1・2のそれぞれで符号化し直す（学習しない）。
- 復号の確認：新しい入れ物を新しい復号器で復号し、O3の段の入れ物をCOSAの復号器で復号したものと、すべての値がビット単位で一致すること。復号したoffset・position scaling・Gaussのスケールが、符号器の（動かし、補った）値から半ステップ以内で、anchorが動かした位置にちょうどあること。台帳の成分の合計がファイルの大きさと一致すること。
- 評価：復号したモデルで、テスト視点のPSNR・SSIM・LPIPS（COSAの`evaluate_views`）。
- 符号器の選択：Lの3つのうち、ファイルがいちばん小さいもの（描画は使わない）。
- 出力：`outputs/E059/<元のrunのoutputs/の下のパス>/`に`scene_L0.bin`〜`scene_L2.bin`と`snap_recode.json`。runごとにW&Bのanalysis run（group E059）と、`docs/experiments/runs.jsonl`の行。

### 対象

- O3の開発用の18本（E023のseed 0、E039のseed 1）。seed 0のうち3本（上の探索）とcounter λ0.002（実装の確認）は見た。seed 1の9本は、まだ見ていない。
- 最終の評価に残している10シーンには、ここでは使わない。

## 判定基準（事前固定。E051からの雑音を見る形）

- **H59**：符号器の選択（L*）vs L = 0（同じ符号化で、動かさない）で、
  - 18点の同じサイズでの対応のある差（kは、L = 0の、同じシーン・seedの曲線のその点の傾き）が、平均 > 2 SE、かつ、どの1点を除いても平均 > 0。seed 1の9点だけでも同じ条件を満たすこと。
  - かつ、3シーン × 2 seedの平均の曲線どうしで、PSNRのBD-rate ≤ −0.5%、SSIM・LPIPSのBD-rate ≤ 0。
  - かつ、全runで復号の確認が通ること。
- 雑音について：学習しないので、比べに学習の揺れは入らない。画質の差は、anchorを動かしたことと、offsetの丸めが変わったことだけから来る（決まった値）。予想は、ファイル−1〜−2%、PSNRの差±0.01 dB以内。
- 記述：L = 1・2それぞれの結果、選ばれたLの分布、geomとoffsetのバイトの変化、元のO3に対して3つの符号化を合わせた変化。

## その後の分岐（事前に固定）

- H59が成り立つ場合：anchorを動かす符号化を、E056・E057と同じく、O3を土台にする系の標準の部品にする（`gsclab.models.cosa_orbit_side`、符号器がLを選ぶ）。最終の評価では、比べる両方の系に同じ符号化を使い、得は別に報告する。
  - 次の形の候補：セルごとにLを選ぶ（position scalingが大きいanchorほど、補う費用が小さい。符号器が、座標の得とoffsetの費用を比べて決め、フラグで送る）。学習の中で動かす（Aの段の始めに動かし、ほかの量を慣らす）。
- 成り立たない場合：どこで失ったか（画質か、offsetか）を記述で分け、記録する。

## 実行

- probe（GPU 3.5 GB、4スレッド、`gsclab.capped`、`gsclab.gpuroom`で確かめてから。LPIPSを含む評価のため3.5 GB）：tmux `e059p`、[`scripts/analysis/probe_E059.sh`](../../scripts/analysis/probe_E059.sh)。1本あたり、3つのLの符号化・復号・評価で約8〜10分。
- 学習のキューが2本で18.6 GBを予約している間は、3.5 GBの空きがない（予算21.5 GB）。空きができたときに始まる。
- 集計：[`gsclab.analysis.snap_anchors`](../../src/gsclab/analysis/snap_anchors.py)が、このノートの集計を書く。

## 経過（判定に使わない）

- 2026-12-04 07:37、probeが始まり（E037のキューが終わって空きができた）、1本目（counter λ0.002 seed 1）のL = 0の評価で、LPIPSのところでGPUのメモリが足りずに止まった（上限3.5 GB）。結果は出ていない。
  - 原因：テスト視点の画像30枚をGPUに置いていた（約0.6 GB）ことと、1.6Kの画像のLPIPS（VGG）が約2.5 GBを使うこと。
  - 対処：画像をCPUに置き、評価のときに1枚ずつGPUへ移す（`gsclab.snap_recode.test_cameras`）。符号化の前後で使ったメモリを、評価の前に放す。上限を4.5 GBにした（学習のキューが17 GB以下を予約しているときに始まる）。符号化・評価・判定基準は変えていない。
- 08:22にprobeが入り直った（4.5 GBの空きができた）。1本あたり11〜23分。
- 10:12、seed 1の6本（λ0.002・0.008）が終わった（途中の記述。判定は18本が揃ってから）。6本ともL = 2が選ばれ、L = 0に対して−1.9〜−3.1%、PSNRの差は−0.015〜+0.006 dB。確認はすべて通った。

- 12-04 14:43、18本が終わった（最後のbonsai λ0.0006 seed 0は14:42。W&Bのリンクは下の集計）。probeが集計を書いた。作業のセッションは12-04 14:10に切れていたので、12-06 03:10に書いた。

## 結論（2026-12-06 03:10）

- **H59：成立**。符号器の選択（18本すべてL = 2）vs L = 0（E056＋E057だけ）で、
  - 同じサイズでの対応のある差：18点で+0.0284 ± 0.0034 dB（18/18が正、drop-oneの最小+0.0268）、まだ見ていなかったseed 1の9点で+0.0249 ± 0.0043 dB（drop-oneの最小+0.0223）。
  - 平均の曲線のBD-rate：PSNR −2.01%、SSIM −2.45%、LPIPS −2.36%。BD-PSNR +0.0276 dB。
  - 18本すべてで、復号の確認（ほかの値の一致、半ステップ以内、anchorの位置）と台帳が通った。
- 記述：
  - ファイルの変化（L = 0に対して）：L = 1で平均−1.48%、L = 2で平均−2.18%（−1.24〜−3.06%）。L = 2が、18本すべてでL = 1より小さかった。
  - L = 2で、座標は平均75.3 KB減り（41.5〜120.5 KB）、offsetは平均15.8 KB増えた（8.1〜24.8 KB）。セルに1つだけの割合は、L = 2で91.7%。
  - 画質の差（L = 2 − L = 0）：PSNRは平均+0.0000 dB（−0.0145〜+0.0093）。SSIM・LPIPSのBD-rateはPSNRより大きく、画質は保たれた。
  - 元のO3のファイルに対して、3つの符号化（E056・E057・E059）を合わせると平均−3.14%、画質の差は平均+0.0000 dB。
  - 時間（L = 2）：符号化は中央値111秒、復号は中央値10.6秒（学習のキューとGPUを分け合った値）。
  - 予備の探索（理想の長さ）ではL = 2が悪く見えたrunもあった（counter λ0.002 seed 0で−0.37%）が、実際の符号器では、どのrunでもL = 2が良かった。探索のoffsetの見積もり（量子化の前の値での理想の長さ）が、実際より大きかったと読む。
- その後（事前に固定した分岐）：
  - anchorを動かす符号化を、E056・E057と同じく、O3を土台にする系の標準の部品にする（`gsclab.models.cosa_orbit_side`、符号器がLを選ぶ）。最終の評価では、比べる両方の系に同じ符号化を使い、得は別に報告する。
  - 次の形の候補：L = 3以上も選べるようにする（18本すべてでL = 2が上限に当たった）、セルごとにLを選ぶ（フラグを送る）、Aの段の始めに動かして慣らす（学習）。
  - 追記（12-06 04:00、予備の探索。判定に使わない）：seed 0の3本でL = 3・4も試すと、L = 3はbonsai λ0.0006だけで0.07ポイント良く、ほかはL = 2より悪かった（[研究ログ](../research_log/2026-12-06_e059_verdict_and_outage.md)）。L = 3以上は、次の形として優先しない。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.snap_anchors` が自動生成）

runの数：18/18

| シーン | λ | seed | 元のO3（B） | L=0（E056＋E057） | L=1 | L=2 | 選んだL | PSNRの差（選んだL − L=0） | 確認 | W&B |
|---|---|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 0 | 5,579,654 | 5,532,390 | 5,476,997（-1.00%） | 5,445,074（-1.58%） | 2 | +0.0004 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/i0si4bv3) |
| counter | 0.002 | 0 | 3,110,340 | 3,081,416 | 3,043,986（-1.21%） | 3,019,503（-2.01%） | 2 | +0.0007 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/adcozeq5) |
| counter | 0.008 | 0 | 1,091,745 | 1,078,621 | 1,064,399（-1.32%） | 1,054,473（-2.24%） | 2 | +0.0006 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/408cti26) |
| kitchen | 0.0006 | 0 | 5,984,952 | 5,939,182 | 5,879,052（-1.01%） | 5,865,763（-1.24%） | 2 | +0.0002 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/yiheozt5) |
| kitchen | 0.002 | 0 | 2,954,930 | 2,929,692 | 2,884,658（-1.54%） | 2,873,550（-1.92%） | 2 | +0.0056 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nl0w1sm7) |
| kitchen | 0.008 | 0 | 978,273 | 966,351 | 946,586（-2.05%） | 939,106（-2.82%） | 2 | +0.0047 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/b37os09t) |
| bonsai | 0.0006 | 0 | 4,874,998 | 4,833,503 | 4,768,328（-1.35%） | 4,722,117（-2.30%） | 2 | +0.0093 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rh1eahyb) |
| bonsai | 0.002 | 0 | 2,509,076 | 2,485,439 | 2,448,649（-1.48%） | 2,419,815（-2.64%） | 2 | -0.0056 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1icg2bf7) |
| bonsai | 0.008 | 0 | 950,289 | 939,325 | 920,142（-2.04%） | 913,049（-2.80%） | 2 | +0.0005 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/yqpcmoco) |
| counter | 0.0006 | 1 | 5,577,109 | 5,529,682 | 5,475,250（-0.98%） | 5,444,354（-1.54%） | 2 | +0.0003 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/u6nkisgd) |
| counter | 0.002 | 1 | 3,081,429 | 3,052,181 | 3,013,752（-1.26%） | 2,989,192（-2.06%） | 2 | -0.0020 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/z6z9i9l2) |
| counter | 0.008 | 1 | 1,076,326 | 1,063,255 | 1,044,626（-1.75%） | 1,033,410（-2.81%） | 2 | -0.0017 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/u66ter5v) |
| kitchen | 0.0006 | 1 | 5,992,730 | 5,946,874 | 5,886,237（-1.02%） | 5,872,337（-1.25%） | 2 | +0.0063 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pclul44q) |
| kitchen | 0.002 | 1 | 2,954,937 | 2,929,414 | 2,884,126（-1.55%） | 2,874,347（-1.88%） | 2 | -0.0145 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wz66cn36) |
| kitchen | 0.008 | 1 | 958,150 | 945,979 | 924,878（-2.23%） | 920,173（-2.73%） | 2 | +0.0060 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nh8f19ej) |
| bonsai | 0.0006 | 1 | 4,872,981 | 4,830,862 | 4,767,854（-1.30%） | 4,723,447（-2.22%） | 2 | +0.0059 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2mwynu47) |
| bonsai | 0.002 | 1 | 2,512,366 | 2,488,285 | 2,444,107（-1.78%） | 2,412,068（-3.06%） | 2 | -0.0130 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zddxnry7) |
| bonsai | 0.008 | 1 | 957,644 | 946,602 | 929,844（-1.77%） | 926,507（-2.12%） | 2 | -0.0029 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lemqn58a) |

- **H59：成立**（同じサイズでの差：18点 +0.0284 ± 0.0034 dB（18/18が正、drop-oneの最小 +0.0268）、seed 1の9点 +0.0249 ± 0.0043 dB（drop-oneの最小 +0.0223）。平均の曲線のBD-rate：PSNR -2.01%、SSIM -2.45%、LPIPS -2.36%。BD-PSNR +0.0276 dB。基準：PSNRのBD-rate ≤ -0.5%、SSIM・LPIPS ≤ 0、雑音を見る条件、全runの確認）
- 記述：元のO3のファイルに対して、3つの符号化（E056・E057・選んだL）を合わせた変化の平均 -3.138%（画質の差の平均 +0.0000 dB）
<!-- results:end -->
