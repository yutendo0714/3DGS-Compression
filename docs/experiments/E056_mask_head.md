# E056：特徴を先に復号し、maskをシーンごとの小さなheadで符号化する（SetCOSAの次の形。学習なし、実バイト）

- 作成：2026-12-04 00:51（目的・方法・判定基準は、判定に使うrunの結果を見る前に固定） / 状態：完了（2026-12-04 02:22。H56・H56-Bとも成立）
- 位置付け：
  - [E055](E055_transfer_probe.md)の「その後の分岐」の最後の項（シーンごとのmaskの文脈は、E055と別に事前登録する）。[RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §7の候補13の、maskの部分。
  - 3案のうちSetCOSA（anchorのslotの集まりを、まとまりとして符号化する）の次の形である。
  - COSAのmaskは、anchorごとの10 slotの1,024通りの並びを、全anchorで共通の頻度表1つで符号化する（表のCDF 2,046 Bを送る）。ファイルの1.7〜2.8%を占め、学習の損失にも入っていない（`offset_mask_bits = 0`）。
  - COSAは特徴を文脈cだけから符号化するので、特徴を先に復号できる。復号した特徴の描画応答は、maskをよく予測する（E055のR1：SELFのMSで、台帳よりファイルの0.29〜0.61%少ない。ただしheadを送るコストを数えていない、2分割の理想の長さ）。
  - E055のS3では、ほかのシーンで学んだheadは移らなかった。そこで、headをシーンごとに当てはめて、その重みを送る（MDLの2部符号）。
- 表現は変えない（学習しない）。符号化だけを変えるので、復号した値と画像の指標は元のrunと同じになり、違いはファイルの大きさだけである。

## 予備の探索（scratchpad。判定に使わない）

- O3のseed 0の9本（E023）で、headの形と大きさを比べた（ファイル全体に対する%、headの重みをfp16で数え、maskのCDFの表を除いた後の差）。
  - 9本のうち、この文書を書き始めた時点で見たのは7本（λ0.002の3本、λ0.0006の3本、λ0.008のcounter）。残りの2本（λ0.008のkitchen・bonsai）も、同じ探索の一部として扱い、判定には使わない。
  - 入力xのロジスティック回帰に、anchorの中の前のslotのbitへの自己回帰を足した形（下のform 2）が、7本すべてで最良か、最良との差が0.01ポイント以内だった（−0.35〜−0.54%）。
  - 隠れ層16のMLPは同じくらい、64 × 64のMLP（E055のMS）は、重みを送るコストで得がほとんど消えた。slotごとのロジスティック回帰（下のform 1）は−0.25〜−0.43%。
  - 実装の確認：counter λ0.002 seed 0で、実際の符号器でファイルが3,110,340 Bから3,094,664 B（−0.504%）になり、復号した値はすべて一致した。

## 方法

### 符号化（[`gsclab.maskcoder`](../../src/gsclab/maskcoder.py)、[`gsclab.models.features_first_mask`](../../src/gsclab/models/features_first_mask.py)）

- 復号の順：座標 → latent → position scaling → **特徴** → **mask** → offset → Gaussのスケール（COSAでは、maskが特徴より前）。
- headの入力x（anchorごとに94個。復号器が持つ量だけ）：
  - 復号したlog position scaling（1）。
  - 描画応答：シーンの描画MLP（不透明度・共分散・色）に、復号した特徴と26の決まった方向（距離の文脈は1）を入れた応答。slotごとに9個（不透明度の平均・最大・正の割合、sigmoid(スケール)の平均3、色の平均3）× 10、anchorごとに3個（slotにわたる不透明度の3つの平均）。
  - runごとに、そのrunの統計で標準化する（float64、CPUで計算。復号器も同じ計算をする）。
- head：xからの基本のlogitに、同じanchorの前のslotのbitへの自己回帰を足す（logit_k = base_k + Σ_{j<k} a_kj m_j）。slotを順に符号化する。
- 形（符号器が全部で符号化して、いちばん小さいものを使う。1バイトで形を送る）：
  - form 0：COSAの表（CDFとCOSAのstreamをそのまま。元の符号化への退避）。
  - form 1：slotごとのロジスティック回帰（slot自身の9個とanchorの4個）＋自己回帰。185個の重み。
  - form 2：94個すべてからのロジスティック回帰＋自己回帰。995個の重み。
- 重みは、そのrunの全anchorで、maskの理想の長さが最小になるように当てはめる（凸なのでL-BFGSで0から）。fp16で送り、符号化もfp16に丸めた値で行う。
- 符号器：COSAのrANS（16ビットの頻度）。slotごとに1回呼ぶ。
- 入れ物：COSAの入れ物のmaskのCDF（2,046 B）を、形の1バイトと、その形の副情報（form 0：COSAのCDF、form 1・2：headの重み）に置き換える。ほかのstreamは、元のファイルとバイト単位で同じである（確かめる）。

### 測り方（[`gsclab.mask_recode`](../../src/gsclab/mask_recode.py)）

- 学習済みのrunの`scene.bin`を、COSAの復号器で1回復号し、maskだけを符号化し直す（学習もcheckpointも使わない）。
- 復号の確認：新しい`scene.bin`を新しい復号器（新しいインスタンス）で復号し、元の`scene.bin`をCOSAの復号器で復号したものと比べる。anchor・特徴・offset・mask・position scaling・Gaussのスケールが、すべてビット単位で一致すること（`torch.equal`）。一致すれば、描画と画像の指標は元のrunと同じである。
- レート：新しい`scene.bin`の実バイト。台帳（[`gsclab.bitstream.ledger`](../../src/gsclab/bitstream.py)）の成分（maskのheadは`mask_head`）の合計が一致すること。
- 出力：`outputs/E056/<元のrunのoutputs/の下のパス>/`に`scene.bin`と`mask_recode.json`。runごとにW&Bのanalysis run（group E056）と、`docs/experiments/runs.jsonl`の行。

### 対象

- A：O3の開発用の18本（[E023](E023_orbit_heldout.md)のseed 0の9本と、[E039](E039_o3_seed_reference.md)のseed 1の9本。counter・kitchen・bonsai × λ0.0006・0.002・0.008）。
  - seed 0の9本は、上の予備の探索で形を選ぶのに使った。seed 1の9本は、まだ見ていない。
- B：O3にE052のAの段を足した18本（[E053](E053_anneal_all_arms.md)のO3。これからの事前登録の手順の基準になる系、[E054](E054_anneal_recipe.md)）。まだ見ていない。
- 記述：E055でDL3DVの12シーンのO3（λ0.002）が揃ったら、同じように測る（新しいシーンへの当てはまり。判定には使わない）。
- 最終の評価に残している10シーンには、ここでは使わない。

## 判定基準（事前固定）

- 変化率：runごとに 100 ×（新しいバイト ÷ 元のバイト − 1）%。
- **H56**：Aのseed 1の9本で、変化率の平均が −0.2%以下、かつAの18本でも平均が −0.2%以下。どちらも、全runで復号の確認と台帳の一致が通ること。
- **H56-B**：Bの18本で、変化率の平均が −0.2%以下、かつ全runで復号の確認と台帳の一致が通ること。
- −0.2%は、E055の分岐の基準（台帳よりファイルの0.2%以上少ない）と同じ大きさである。
- 雑音について（事前に書いておく）：
  - 復号した値が元のrunと同じなので、画像の指標も同じであり、対応のある比べは、学習の揺れを含まない（同じrunのファイルの大きさだけが違う）。
  - そのため、判定はファイルの大きさの変化だけで行う。
  - 予想される大きさは、BD-rateで約−0.4%、同じサイズでのdBで約+0.005 dBである。seedの揺れ（1点あたり約0.07 dB）よりずっと小さいが、学習を変えないので、揺れに埋もれない。
  - あわせて、BD-rate・BD-PSNR（シーンごとの曲線と、データセットの平均の曲線）と、同じサイズでのdB（k × −Δln(サイズ)、kはそのrunの曲線のその点の傾き）の平均 ± SEを出す。
- 記述：形の選ばれ方、SELF（E055のMS）の減りのうち実現した割合、λごとの平均、符号化・復号の時間。

## その後の分岐（事前に固定）

- H56とH56-Bがどちらも成り立つ場合：
  - このmaskの符号化を、O3を土台にする系の標準の部品にする。最終の評価（10シーン）では、比べる両方の系に同じ符号化を使い、この符号化の得は別に報告する。
  - 次の形：E055のS4でmaskのheadが移る場合は、送らない共有のmaskの確率モデル（headの重みを送らずに済む）と比べる。移らない場合は、ほかのstream（Gaussのスケールなど）を、先に復号した特徴で条件づける形を調べる（予備の測定では、Gaussのスケールで約−0.1%）。
- どちらかが成り立たない場合：結果を記録し、headの大きさとレートの関係（低いレートでは、重みを送るコストの割合が大きい）を記述で調べる。

## 実行

- probe（GPU 2 GB、4スレッド、`gsclab.capped`、`gsclab.gpuroom`で確かめてから）：tmux `e056p`、[`scripts/analysis/probe_E056.sh`](../../scripts/analysis/probe_E056.sh)。学習のキューの横で回す。1本あたり1〜2分。
- 集計：[`gsclab.analysis.mask_head`](../../src/gsclab/analysis/mask_head.py)が、このノートの集計を書く。

## 経過（判定に使わない）

- 2026-12-04 01:02、probeを始めた（tmux `e056p`）。
- 01:41、1本ごとに新しいPythonのプロセスを立てる形では、torchなどを/workspace（WSLのWindowsのドライブ）から読み込むのに、学習のキューの横で1本あたり約5分かかっていた（38分で4本）。止めて、全runを1つのプロセスで回す形にし、01:43に入れ直した（終わった4本は飛ばした）。符号化と判定基準は変えていない。
- 02:21、36本が終わった。

## 結論（2026-12-04 02:22）

- **H56：成立**。Aの18本で、ファイルの変化の平均は−0.446%（seed 1の9本：−0.450%、seed 0の9本：−0.443%）。18本すべてで、復号した値（anchor・特徴・offset・mask・position scaling・Gaussのスケール）が元のrunとビット単位で一致し、ほかのstreamはバイト単位で同じで、台帳の成分の合計がファイルの大きさと一致した。
- **H56-B：成立**。O3 ＋ Aの段（E053）の18本で、変化の平均は−0.437%。確認はすべて通った。
- 強さ（雑音について、事前に書いたとおり）：
  - 画像の指標は元のrunと同じなので、差はファイルの大きさだけで、学習の揺れを含まない。
  - A：BD-rate −0.424%、BD-PSNR +0.0056 dB。同じサイズでのdBは+0.0053 ± 0.0003（18/18が正）。B：BD-rate −0.417%、同じサイズで+0.0055 ± 0.0003 dB（18/18）。
  - seedの揺れ（1点あたり約0.07 dB）よりずっと小さいが、学習を変えないので、確かに得られる小さな得である。
- 記述：
  - 形は、18本のうち14本でform 2（94個からのロジスティック回帰＋自己回帰）、λ0.008のkitchen・bonsaiの4本でform 1（slotごとの小さなhead）が選ばれた。COSAの表（form 0）が選ばれたrunはない。
  - λごとの変化の平均：λ0.0006 −0.51%、λ0.002 −0.45%、λ0.008 −0.38%。
  - E055のSELF（headを送るコストを数えない理想の長さ）の減り、0.483%に対して、実際に0.446%を得た（maskのCDFの表を送らなくなる分を含む）。λ0.008では、表の分（ファイルの約0.2%）が効いて、SELFの減りより大きい。
  - 時間：符号化し直し（headの当てはめを含む）は中央値45秒、復号は中央値3.9秒（描画応答の計算を含む。学習のキューとGPUを分け合った値）。
- その後（事前に固定した分岐）：
  - このmaskの符号化を、O3を土台にする系の標準の部品にする。最終の評価（10シーン）では、比べる両方の系に同じ符号化を使い、この符号化の得は別に報告する。
  - 次の形は、E055のS4の結果で決める。maskのheadがDL3DVの12シーンから移る場合は、送らない共有のmaskの確率モデルと比べる。移らない場合は、ほかのstream（Gaussのスケールなど）を、先に復号した特徴で条件づける形を調べる。
  - DL3DVの12シーンのO3（E055のS4のrun）が揃ったら、同じprobeで記述として測る（`scripts/analysis/probe_E056.sh`をもう一度回す。終わったrunは飛ばす）。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.mask_head` が自動生成）

#### A：O3の開発用の18本

| シーン | λ | seed | 元のバイト | 新しいバイト | 変化 | mask：元 → 新（B） | 形 | 確認 | W&B |
|---|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 0 | 5,579,654 | 5,549,691 | -0.537% | 111,843 → 81,880 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/81yw92bu) |
| counter | 0.002 | 0 | 3,110,340 | 3,094,664 | -0.504% | 74,650 → 58,974 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zqufi173) |
| counter | 0.008 | 0 | 1,091,745 | 1,087,087 | -0.427% | 33,094 → 28,436 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ppkbadi8) |
| kitchen | 0.0006 | 0 | 5,984,952 | 5,958,421 | -0.443% | 105,499 → 78,968 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ewwucxo9) |
| kitchen | 0.002 | 0 | 2,954,930 | 2,944,476 | -0.354% | 66,392 → 55,938 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ipf8mus7) |
| kitchen | 0.008 | 0 | 978,273 | 975,002 | -0.334% | 25,413 → 22,142 | slot_logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1zpjhw80) |
| bonsai | 0.0006 | 0 | 4,874,998 | 4,848,688 | -0.540% | 88,673 → 62,363 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/chxiafye) |
| bonsai | 0.002 | 0 | 2,509,076 | 2,497,090 | -0.478% | 54,281 → 42,295 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/um520wkr) |
| bonsai | 0.008 | 0 | 950,289 | 946,805 | -0.367% | 24,066 → 20,582 | slot_logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/v3j1ul8b) |
| counter | 0.0006 | 1 | 5,577,109 | 5,547,026 | -0.539% | 112,127 → 82,044 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9tphiz4n) |
| counter | 0.002 | 1 | 3,081,429 | 3,065,514 | -0.516% | 74,787 → 58,872 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/di02z6fp) |
| counter | 0.008 | 1 | 1,076,326 | 1,071,715 | -0.428% | 32,995 → 28,384 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sz90aden) |
| kitchen | 0.0006 | 1 | 5,992,730 | 5,966,146 | -0.444% | 105,776 → 79,192 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/jqmdi990) |
| kitchen | 0.002 | 1 | 2,954,937 | 2,944,336 | -0.359% | 67,395 → 56,794 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/v7ry8q46) |
| kitchen | 0.008 | 1 | 958,150 | 954,795 | -0.350% | 26,092 → 22,737 | slot_logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nez4q8su) |
| bonsai | 0.0006 | 1 | 4,872,981 | 4,846,083 | -0.552% | 88,954 → 62,056 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/jh6oiya1) |
| bonsai | 0.002 | 1 | 2,512,366 | 2,500,000 | -0.492% | 54,506 → 42,140 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9njmyx10) |
| bonsai | 0.008 | 1 | 957,644 | 954,149 | -0.365% | 24,122 → 20,627 | slot_logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zrb0lim3) |

- λごとの変化の平均：λ0.0006 -0.509%（6本）、λ0.002 -0.450%（6本）、λ0.008 -0.379%（6本）
- **H56：成立**（変化の平均：all -0.446%、seed 1 -0.450%。基準 ≤ -0.2%。復号の確認と台帳：すべて通過）
- BD-rate -0.424%・BD-PSNR +0.0056 dB（シーン・seedごとの平均）、平均の曲線で -0.424%・+0.0056 dB。同じサイズでのdB：+0.0053 ± 0.0003（18/18が正）。

#### B：O3 ＋ Aの段（E053）の18本

| シーン | λ | seed | 元のバイト | 新しいバイト | 変化 | mask：元 → 新（B） | 形 | 確認 | W&B |
|---|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 0 | 5,709,418 | 5,679,471 | -0.525% | 111,843 → 81,896 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/w4zxv4yc) |
| counter | 0.002 | 0 | 3,158,012 | 3,142,389 | -0.495% | 74,650 → 59,027 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6paio0hq) |
| counter | 0.008 | 0 | 1,092,634 | 1,088,006 | -0.424% | 33,094 → 28,466 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5vv8xmk1) |
| kitchen | 0.0006 | 0 | 6,119,496 | 6,093,058 | -0.432% | 105,499 → 79,061 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/drmcsh92) |
| kitchen | 0.002 | 0 | 3,010,605 | 3,000,206 | -0.345% | 66,392 → 55,993 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/d4t2jj25) |
| kitchen | 0.008 | 0 | 983,548 | 980,288 | -0.331% | 25,413 → 22,153 | slot_logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/igbse8dc) |
| bonsai | 0.0006 | 0 | 4,988,767 | 4,962,593 | -0.525% | 88,673 → 62,499 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zkty6khg) |
| bonsai | 0.002 | 0 | 2,558,502 | 2,546,579 | -0.466% | 54,281 → 42,358 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/onz6g4qi) |
| bonsai | 0.008 | 0 | 962,244 | 958,793 | -0.359% | 24,066 → 20,615 | slot_logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hfzpyadz) |
| counter | 0.0006 | 1 | 5,720,411 | 5,690,377 | -0.525% | 112,127 → 82,093 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4xd0udi2) |
| counter | 0.002 | 1 | 3,139,015 | 3,123,176 | -0.505% | 74,787 → 58,948 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/k1qp88e7) |
| counter | 0.008 | 1 | 1,091,551 | 1,086,957 | -0.421% | 32,995 → 28,401 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6ga6kh1l) |
| kitchen | 0.0006 | 1 | 6,124,164 | 6,097,576 | -0.434% | 105,776 → 79,188 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q68azwmd) |
| kitchen | 0.002 | 1 | 3,001,993 | 2,991,398 | -0.353% | 67,395 → 56,800 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/r3g4hlh7) |
| kitchen | 0.008 | 1 | 970,382 | 967,027 | -0.346% | 26,092 → 22,737 | slot_logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/09wsieys) |
| bonsai | 0.0006 | 1 | 4,964,313 | 4,937,573 | -0.539% | 88,954 → 62,214 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7bci899a) |
| bonsai | 0.002 | 1 | 2,555,426 | 2,543,145 | -0.481% | 54,506 → 42,225 | logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/04q6zpvf) |
| bonsai | 0.008 | 1 | 967,218 | 963,739 | -0.360% | 24,122 → 20,643 | slot_logistic | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qqi8ybrf) |

- λごとの変化の平均：λ0.0006 -0.497%（6本）、λ0.002 -0.441%（6本）、λ0.008 -0.373%（6本）
- **H56-B：成立**（変化の平均：all -0.437%。基準 ≤ -0.2%。復号の確認と台帳：すべて通過）
- BD-rate -0.417%・BD-PSNR +0.0057 dB（シーン・seedごとの平均）、平均の曲線で -0.417%・+0.0058 dB。同じサイズでのdB：+0.0055 ± 0.0003（18/18が正）。

<!-- results:end -->
