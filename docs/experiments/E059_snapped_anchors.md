# E059：セルに1つだけのanchorを、セルの中心へ動かしてoffsetで補い、座標の細かいレベルを送らない（学習なし）

- 作成：2026-12-04 06:33（目的・方法・判定基準は、判定に使うrunの結果を見る前に固定） / 状態：事前登録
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

## 結論

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.snap_anchors` が自動生成）

runの数：0/18

| シーン | λ | seed | 元のO3（B） | L=0（E056＋E057） | L=1 | L=2 | 選んだL | PSNRの差（選んだL − L=0） | 確認 | W&B |
|---|---|---|---|---|---|---|---|---|---|---|

- H59：18本が揃ってから判定する。
<!-- results:end -->
