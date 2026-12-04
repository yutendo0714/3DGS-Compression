# E057：anchorの座標を、すでに復号した隣の占有で条件づけて符号化する（学習なし、実バイト）

- 作成：2026-12-04 03:15（目的・方法・判定基準は、判定に使うrunの結果を見る前に固定） / 状態：完了（2026-12-04 03:50。H57成立）
- 位置付け：
  - [RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §7の候補17。下からの分析（どこにビットがあるか）と、点群の符号化の分野（八分木の占有を隣の占有で条件づける、G-PCCやOctAttentionの考え方）から借りた形の組み合わせ。
  - anchorの座標（geom）は、O3のファイルの5〜20%を占める（低いレートほど大きい）。COSAの符号器（`scaffold_codec/octree.py`）は、八分木の占有のバイトを、レベルごとに1つの256通りの頻度表で符号化し（表を1レベル510 B送る）、近くのノードを見ない。
  - [E056](E056_mask_head.md)と同じく、表現を変えない（学習しない）符号化だけの変更なので、学習済みのrunの`scene.bin`を符号化し直して測れる。E056と重ねて使える。
- 予備の探索（[研究ログ](../research_log/2026-12-04_mask_head.md)、scratchpad。判定に使わない）：
  - O3のseed 0の9本で、数えながら学ぶ適応的な符号の理想の長さを見た（1つずつ復号する形で、geomの−6〜−8%）。ビットの60%は細かい3レベルにあり、そこでは文脈がほとんど効かない。
  - まとめて復号できる形（下の方法）のロジスティック回帰を、seed 0のcounter λ0.002・kitchen λ0.008・bonsai λ0.0006で試し、文脈の特徴を選んだ（重み241個：−5.4・−6.3・−2.6%、601個：counter −5.6%・bonsai −3.5%）。
  - 実装の確認：seed 0のcounter λ0.008（座標の往復が一致、geom −6.26%）とcounter λ0.002（ファイル −0.426%、E056と合わせて−0.930%、復号した値はすべて一致）。
  - O3 ＋ Aの段（E053）の座標とmaskは、O3とバイト単位で同じである（Aの段はanchorとmaskを動かさない）。そのため、E056のB（O3 ＋ Aの段）にあたる組は、ここでは判定に使わない（記述）。

## 方法

### 符号化（[`gsclab.geomcoder`](../../src/gsclab/geomcoder.py)、[`gsclab.models.context_octree`](../../src/gsclab/models/context_octree.py)）

- 八分木のレベルの作り方、粗いレベル（512ノード未満）の符号化、復号した座標の並びは、COSAと同じ。
- 各レベルで、ノードを座標の偶奇（x & 1, y & 1, z & 1）で8つの組に分け、組の順に、組の中の全ノードの子のビット0〜7を、ビットごとにまとめて復号する。
- 子のビットの文脈（復号器が持つ量だけ）：
  - その子の面で接する6つと、辺で接する12の、細かいレベルの隣について、占有が分かっていて占有されている数と、（面は）分かっていて空の数。分かっている：隣の親ノードが無い（空）、前の組に属する、または同じノードで前のビット。同じ組のほかのノードは、互いの隣の親にならない。
  - ビットの番号、そのノードですでに立ったビットの数、ノード自身の面で接するノードの数（同じレベル）、レベルの細かさ（一番細かいレベルから0・1・2・3以上）。
- これらの値と、いくつかの組み合わせ（レベルの細かさとの組など）のone-hotのロジスティック回帰（重み601個）。符号器がそのシーンの全ビットで当てはめ、fp16で送る。
- 符号器：COSAのrANS。組とビットごとに1回呼ぶ。
- 座標のstreamの先頭に1バイトの形を置く（0：COSAの八分木、1：文脈つき）。符号器は小さいほうを使う。ほかの部分は変えない。

### 測り方（[`gsclab.geom_recode`](../../src/gsclab/geom_recode.py)）

- 学習済みのrunの`scene.bin`をCOSAの復号器で1回復号し、座標のstreamだけを置き換える。
- 復号の確認：新しい`scene.bin`を新しい復号器（新しいインスタンス）で復号し、元の復号と比べる。anchor・特徴・offset・mask・position scaling・Gaussのスケールが、ビット単位で一致すること。ほかの部分（ヘッダ、ネットワーク、maskのCDF、ほかのstream）がバイト単位で同じこと。
- レート：新しい`scene.bin`の実バイト。台帳の成分の合計が一致すること。
- 記述：同じ座標のstreamを、E056の入れ物（features-firstのmask）に入れたものも、同じように確かめて大きさを出す（両方の符号化を重ねたときの得）。
- 出力：`outputs/E057/<元のrunのoutputs/の下のパス>/`に`scene.bin`・`scene_with_mask.bin`・`geom_recode.json`。runごとにW&Bのanalysis run（group E057）と、`docs/experiments/runs.jsonl`の行。

### 対象

- A：O3の開発用の18本（E023のseed 0の9本、E039のseed 1の9本）。seed 0の9本のうち、counter λ0.002・λ0.008、kitchen λ0.008、bonsai λ0.0006は、上の探索で見た。seed 1の9本は、まだ見ていない。
- 記述：B（E053のO3 ＋ Aの段の18本。座標はAと同じ）、E055のDL3DVの12シーンのO3（揃ったら。新しいシーンへの当てはまり）。
- 最終の評価に残している10シーンには、ここでは使わない。

## 判定基準（事前固定。E056と同じ形）

- 変化率：runごとに 100 ×（新しいバイト ÷ 元のバイト − 1）%。
- **H57**：Aのseed 1の9本で、変化率の平均が −0.2%以下、かつAの18本でも平均が −0.2%以下。全runで、復号の確認と台帳の一致が通ること。
- 雑音について：復号した値が元のrunと同じなので、画像の指標も同じで、比べに学習の揺れは入らない。BD-rate・BD-PSNR、同じサイズでのdBの平均 ± SEも出す。
- 記述：geomの変化（%）、レベルごとの細かさ、E056と合わせた変化、符号化・復号の時間（座標の復号はCPUで、COSAより遅い）。

## その後の分岐（事前に固定）

- H57が成り立つ場合：この座標の符号化を、E056のmaskの符号化と同じく、O3を土台にする系の標準の部品にする。最終の評価では、比べる両方の系に同じ符号化を使い、得は別に報告する。
  - 次の形の候補：1つずつ復号する形（geomの−6〜−8%、C++の復号器が要る）、シーンをまたいで共有する占有の確率モデル（送らない。座標の局所の形は、学んだ特徴よりシーンをまたいで移りやすいと考えられる。E055の結果とあわせて決める）。
- 成り立たない場合：結果を記録し、レートやシーンごとの違いを記述で調べる。

## 実行

- probe（GPU 2 GB、4スレッド、`gsclab.capped`、`gsclab.gpuroom`で確かめてから）：tmux `e057p`、[`scripts/analysis/probe_E057.sh`](../../scripts/analysis/probe_E057.sh)。全runを1つのプロセスで回す。
- 集計：[`gsclab.analysis.geom_context`](../../src/gsclab/analysis/geom_context.py)が、このノートの集計を書く（Bの組も表に出すが、判定はAだけ）。

## 経過（判定に使わない）

- 2026-12-04 03:16、probeを始めた（tmux `e057p`、全runを1つのプロセスで）。
- 03:50、Aの18本が終わった（Bの18本は記述として続く）。
- 04:18、Bの18本（記述）も終わった。変化の平均−0.527%、E056と重ねて−0.964%。確認はすべて通った。

## 結論（2026-12-04 03:50）

- **H57：成立**。Aの18本で、ファイルの変化の平均は−0.535%（seed 1の9本：−0.538%、seed 0の9本：−0.532%）。18本すべてで、復号した値（anchor・特徴・offset・mask・position scaling・Gaussのスケール）が元のrunとビット単位で一致し、ほかの部分はバイト単位で同じで、台帳の成分の合計がファイルの大きさと一致した。
- 強さ：BD-rate −0.587%、BD-PSNR +0.0077 dB。同じサイズでのdBは+0.0072 ± 0.0011（18/18が正）。画像の指標は元と同じなので、学習の揺れを含まない。
- 記述：
  - 18本すべてで、文脈つきの形（form 1）が選ばれた。geomは平均−5.0%（−3.4〜−6.1%）。λごとのファイルの変化：λ0.0006 −0.32%、λ0.002 −0.47%、λ0.008 −0.82%（低いレートほど、geomの割合が大きいので効く）。
  - E056のmaskの符号化と重ねると、平均−0.98%（−0.77〜−1.27%）。重ねたものも、全runで復号した値が一致した。
  - 時間：符号化は中央値42秒（重みの当てはめを含む）。復号は中央値18秒で、COSA（数秒）より遅い（座標の文脈の計算をCPUで、組とビットごとに行うため）。
  - 予備の探索では、この文脈のモデルは、3つの開発用シーンの間では移り方が弱かった（ほかの2シーンで当てはめると、bonsaiでほぼ消える。[研究ログ](../research_log/2026-12-04_mask_head.md)）。
- その後（事前に固定した分岐）：
  - この座標の符号化を、E056のmaskの符号化と同じく、O3を土台にする系の標準の部品にする（`gsclab.models.cosa_orbit_side`が両方を持つ）。最終の評価では、比べる両方の系に同じ符号化を使い、得は別に報告する。
  - 次の形の候補（記録）：1つずつ復号する形（geomの−6〜−8%、C++の復号器が要る。復号の時間も縮む）、シーンをまたいで共有する占有のモデル（3シーンでは移りが弱い。DL3DVの12シーンのO3が揃ったら、学ぶシーンを増やしたときに移るかを記述で見る）。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.geom_context` が自動生成）

#### A：O3の開発用の18本

| シーン | λ | seed | 元のバイト | 新しいバイト | 変化 | geom：元 → 新（B） | 形 | 確認 | E056と合わせた変化 | W&B |
|---|---|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 0 | 5,579,654 | 5,562,353 | -0.310% | 325,738 → 308,437 | context | OK | -0.847% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4u5c79co) |
| counter | 0.002 | 0 | 3,110,340 | 3,097,092 | -0.426% | 247,994 → 234,746 | context | OK | -0.930% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rs1t486i) |
| counter | 0.008 | 0 | 1,091,745 | 1,083,279 | -0.775% | 139,201 → 130,735 | context | OK | -1.202% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6mbu3bni) |
| kitchen | 0.0006 | 0 | 5,984,952 | 5,965,713 | -0.321% | 353,330 → 334,091 | context | OK | -0.765% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/crvxaubb) |
| kitchen | 0.002 | 0 | 2,954,930 | 2,940,146 | -0.500% | 273,057 → 258,273 | context | OK | -0.854% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0knlgtgu) |
| kitchen | 0.008 | 0 | 978,273 | 969,622 | -0.884% | 143,525 → 134,874 | context | OK | -1.219% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zk8nupqs) |
| bonsai | 0.0006 | 0 | 4,874,998 | 4,859,813 | -0.311% | 440,146 → 424,961 | context | OK | -0.851% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/btwye954) |
| bonsai | 0.002 | 0 | 2,509,076 | 2,497,425 | -0.464% | 318,895 → 307,244 | context | OK | -0.942% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/erbqcfmy) |
| bonsai | 0.008 | 0 | 950,289 | 942,809 | -0.787% | 173,307 → 165,827 | context | OK | -1.154% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/oynenae0) |
| counter | 0.0006 | 1 | 5,577,109 | 5,559,765 | -0.311% | 326,838 → 309,494 | context | OK | -0.850% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4wcufdw9) |
| counter | 0.002 | 1 | 3,081,429 | 3,068,096 | -0.433% | 249,145 → 235,812 | context | OK | -0.949% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/e3gc6g4w) |
| counter | 0.008 | 1 | 1,076,326 | 1,067,866 | -0.786% | 138,846 → 130,386 | context | OK | -1.214% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gn7rftdc) |
| kitchen | 0.0006 | 1 | 5,992,730 | 5,973,458 | -0.322% | 354,096 → 334,824 | context | OK | -0.765% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/effip7lc) |
| kitchen | 0.002 | 1 | 2,954,937 | 2,940,015 | -0.505% | 275,757 → 260,835 | context | OK | -0.864% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6sk2cibn) |
| kitchen | 0.008 | 1 | 958,150 | 949,334 | -0.920% | 147,241 → 138,425 | context | OK | -1.270% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/47j7hp5c) |
| bonsai | 0.0006 | 1 | 4,872,981 | 4,857,760 | -0.312% | 443,793 → 428,572 | context | OK | -0.864% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/l3wczv06) |
| bonsai | 0.002 | 1 | 2,512,366 | 2,500,651 | -0.466% | 320,024 → 308,309 | context | OK | -0.958% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ilvehv3r) |
| bonsai | 0.008 | 1 | 957,644 | 950,097 | -0.788% | 174,926 → 167,379 | context | OK | -1.153% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ol8dji8n) |

- λごとの変化の平均：λ0.0006 -0.315%（6本）、λ0.002 -0.466%（6本）、λ0.008 -0.824%（6本）
- **H57：成立**（変化の平均：all -0.535%、seed 1 -0.538%。基準 ≤ -0.2%。復号の確認と台帳：すべて通過）
- BD-rate -0.587%・BD-PSNR +0.0077 dB（シーン・seedごとの平均）、平均の曲線で -0.586%・+0.0076 dB。同じサイズでのdB：+0.0072 ± 0.0011（18/18が正）。
- 記述：E056のmaskの符号化と合わせた変化の平均 -0.981%（18本）

#### B（記述）：O3 ＋ Aの段（E053）の18本。座標はAと同じ

| シーン | λ | seed | 元のバイト | 新しいバイト | 変化 | geom：元 → 新（B） | 形 | 確認 | E056と合わせた変化 | W&B |
|---|---|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 0 | 5,709,418 | 5,692,117 | -0.303% | 325,738 → 308,437 | context | OK | -0.828% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1asz8wgm) |
| counter | 0.002 | 0 | 3,158,012 | 3,144,764 | -0.420% | 247,994 → 234,746 | context | OK | -0.914% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/i01qbdw7) |
| counter | 0.008 | 0 | 1,092,634 | 1,084,168 | -0.775% | 139,201 → 130,735 | context | OK | -1.198% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/iajqw40e) |
| kitchen | 0.0006 | 0 | 6,119,496 | 6,100,257 | -0.314% | 353,330 → 334,091 | context | OK | -0.746% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/soc8j0gm) |
| kitchen | 0.002 | 0 | 3,010,605 | 2,995,821 | -0.491% | 273,057 → 258,273 | context | OK | -0.836% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/s8s10kh0) |
| kitchen | 0.008 | 0 | 983,548 | 974,897 | -0.880% | 143,525 → 134,874 | context | OK | -1.211% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/spekmrwq) |
| bonsai | 0.0006 | 0 | 4,988,767 | 4,973,582 | -0.304% | 440,146 → 424,961 | context | OK | -0.829% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/epge3j9k) |
| bonsai | 0.002 | 0 | 2,558,502 | 2,546,851 | -0.455% | 318,895 → 307,244 | context | OK | -0.921% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/i1dx3csp) |
| bonsai | 0.008 | 0 | 962,244 | 954,764 | -0.777% | 173,307 → 165,827 | context | OK | -1.136% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/k82k66br) |
| counter | 0.0006 | 1 | 5,720,411 | 5,703,067 | -0.303% | 326,838 → 309,494 | context | OK | -0.828% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/d0avond0) |
| counter | 0.002 | 1 | 3,139,015 | 3,125,682 | -0.425% | 249,145 → 235,812 | context | OK | -0.929% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wvx8w7ni) |
| counter | 0.008 | 1 | 1,091,551 | 1,083,091 | -0.775% | 138,846 → 130,386 | context | OK | -1.196% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/vkxgucci) |
| kitchen | 0.0006 | 1 | 6,124,164 | 6,104,892 | -0.315% | 354,096 → 334,824 | context | OK | -0.749% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/f19viuos) |
| kitchen | 0.002 | 1 | 3,001,993 | 2,987,071 | -0.497% | 275,757 → 260,835 | context | OK | -0.850% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/53moajxf) |
| kitchen | 0.008 | 1 | 970,382 | 961,566 | -0.909% | 147,241 → 138,425 | context | OK | -1.254% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ypyfagnc) |
| bonsai | 0.0006 | 1 | 4,964,313 | 4,949,092 | -0.307% | 443,793 → 428,572 | context | OK | -0.845% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5twvqcut) |
| bonsai | 0.002 | 1 | 2,555,426 | 2,543,711 | -0.458% | 320,024 → 308,309 | context | OK | -0.939% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ctx1y1ol) |
| bonsai | 0.008 | 1 | 967,218 | 959,671 | -0.780% | 174,926 → 167,379 | context | OK | -1.140% | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/w6fm8kdo) |

- λごとの変化の平均：λ0.0006 -0.308%（6本）、λ0.002 -0.458%（6本）、λ0.008 -0.816%（6本）
- 変化の平均：all -0.527%。復号の確認と台帳：すべて通過（判定には使わない）
- BD-rate -0.573%・BD-PSNR +0.0079 dB（シーン・seedごとの平均）、平均の曲線で -0.572%・+0.0078 dB。同じサイズでのdB：+0.0074 ± 0.0012（18/18が正）。
- 記述：E056のmaskの符号化と合わせた変化の平均 -0.964%（18本）

<!-- results:end -->
