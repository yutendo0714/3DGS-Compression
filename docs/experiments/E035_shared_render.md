# E035：形3の関門 — シーンをまたいで共有する描画MLP（DL3DVで学び、固定し、送らない）で、Scaffold-GSの段の画質がどれだけ落ちるか

- 作成：2026-11-22 11:26（目的・仮説・判定基準は結果を見る前に固定） / 状態：完了（2026-11-23 02:34、G35a不成立）
- 位置付け：
  - 新テーマ（[RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §7）の形3（共通の特徴空間）の最初の関門。
  - COSAでは、特徴を絵に戻す描画MLP（opacity・共分散・色の3つ）をシーンごとに学び、ファイルで送る。MLPの1層目は特徴の任意の可逆な線形変換を吸収するので、特徴の座標はシーンごとに違う。そこから先の確率モデルも、すべてシーンごとである。シーンをまたいで学んだ辞書を特徴に使うには、特徴の意味を全シーンで同じにする必要がある。
  - 画像の圧縮（DCAEを含む）では、符号器と復号器がすべての画像で共通なので、潜在空間が共通になり、辞書が意味を持つ。描画MLPをシーンをまたいで共有すれば、3DGSでも同じ状況になる。そうすれば、次の段階（確率モデルの共有、特徴の典型構造の辞書）に進める。
  - 共有したMLPは送らなくてよい（λ0.002で約0.45%、λ0.008で約1.3%）。また、送らないので、幅を大きくしても費用がかからない（容量のただ乗り）。
  - 最大の危険は画質。COSAの率と画質の傾きでは、0.1 dBは約6%のレートにあたる。この関門で、まず画質の損を測る。
- 開発用のシーン：counter・kitchen・bonsai（新テーマの開発用、§7）。共有MLPを学ぶシーンは、評価に使わないDL3DVから取る。

## 方法

- 共有MLPの学習：[`gsclab.models.scaffold_shared_pretrain`](../../src/gsclab/models/scaffold_shared_pretrain.py)。
  - DL3DV（[DATASETS.md](../DATASETS.md)）の223シーンから、seed 20261122で8シーンを選んだ（下の表）。
  - 8シーンで同時に、公式のScaffold-GS 15Kを回す。描画MLPの3つだけを全シーンで共有し、1つのAdamで、公式のMLPの学習率の予定で学ぶ。シーンは1 iterationずつ交代する。各シーンは15K iteration、共有MLPは12万回更新される。
  - 各シーンの残りは公式どおり（自分のanchor・密度の調整・学習率の予定）。DL3DVの画像は約960×540（`resolution: -1`で縮小なし）。voxelの大きさは自動（`physical_voxel_size: 0`）。
  - 2つの幅で学ぶ：**S32**（隠れ層32、公式と同じ）、**S128**（隠れ層128）。

  | 学習に使うDL3DVのシーン（hashの先頭10文字） | 画像の数 |
  |---|---|
  | 074b659720 | 317 |
  | 43975facb2 | 417 |
  | 6fbb0354e2 | 338 |
  | 9689fea83d | 372 |
  | a9b62a7796 | 328 |
  | bc292846dd | 335 |
  | bd0f9df661 | 320 |
  | c54e29f37a | 326 |

- 開発用のシーンでのScaffold-GS 15K：[`gsclab.models.scaffold_shared`](../../src/gsclab/models/scaffold_shared.py)。描画MLPを入れ替えて固定し、anchorだけを学ぶ。それ以外は公式の段と同じ（設定・iteration・seed 0）。

  | 系 | 描画MLP |
  |---|---|
  | A0 | 公式（シーン自身のMLPを学ぶ。既存の`outputs/scaffold15k`） |
  | A-S32 | S32を固定 |
  | A-S128 | S128を固定 |
  | A-R32 | 乱数で初期化したままの幅32のMLP（seed 0）を固定（対照：どのシーンからも学んでいない復号器） |

- 実装の確認（テスト、[`tests/test_gsclab.py`](../../tests/test_gsclab.py)）：
  - 共有MLPは指紋（重みのsha256）で読み書きでき、入れたモデルでは固定される。Scaffold-GSの段の保存は、共有MLPをそのまま書き出す。
  - 符号化の段（[`gsclab.models.cosa_shared`](../../src/gsclab/models/cosa_shared.py)、段階Bで使う）：共有MLPを使わない設定は公式のfloatと1バイトも違わない。使うと、ファイルは公式の描画MLPのバイトのちょうど分だけ短くなり（台帳の`render_mlp`が0）、復号器は設定から同じMLPを作り、属性を半ステップ以内に戻す。
- 試運転（本番の前）：DL3DVの2シーン・解像度1/4・各300 iterationの共有学習と、counterでの固定したMLPの段が、最後まで通ることを確かめる。

## 判定基準（事前固定）

- 指標：テスト視点のPSNR（8 bitに丸めた描画、公式の評価）。3シーンの平均。
- **G35a**：max(A-S32, A-S128) ≥ A0 − 0.10 dB。
- 3つの系の3シーンが揃った時点で判定する。外れ値は除外しない。

判定：

- 成立 → 段階B（符号化の段）を、別のノートで事前登録する：COSAのfloatに、成立した共有MLP（2つとも成立なら平均PSNRの高いほう）を固定して入れ、描画MLPを送らない。開発用の3シーン × 3レートで、E023のO0（公式のfloat）とBD-rateで比べる。そのあと、確率モデルの共有と、特徴の典型構造の辞書（段階C）へ進む。
- 不成立 → 「8シーンで学んだ共有の描画MLPは、Scaffold-GSの段で0.1 dBより大きく画質を落とす」と記録する。形3は閉じずに、次の形を設計する：シーンごとの小さな補正（例：共有MLPの最後の層だけをシーンごとに学んで送る、FiLM）、学習に使うシーンを増やす、幅をさらに大きくする。

記述（判定に使わない）：シーンごとのPSNR・SSIM・LPIPS、anchorの数、学習の時間、A-R32との差（共有MLPを学ぶことの効果）、共有学習の各DL3DVシーンの最後のPSNR（共有MLPがそのシーンたちにどれだけ合ったか）。

## 実行

- 共有学習（S32 → S128）と、開発用の9 run（A-S32・A-S128・A-R32 × 3シーン）を、`gsclab.launch`経由で回す（W&Bと`runs.jsonl`）。
- E032のプールは、いま走っているflowers λ0.002が終わったところで一時停止する（GPUのメモリの枠をE035に回すため。E032の設計は変えない。E035のあとで再開する）。
- 各runは`GSCLAB_GPU_FRACTION`で上限をかけ、`gsclab.gpuroom`で空きを確かめてから始める。

## 経過

- 2026-11-22 12:06〜12:31、試運転（DL3DVの2シーン × 解像度1/4 × 各300 iterの共有学習 → counterで固定したMLPの段 → 符号化の段600 iter）：
  - 最初の試運転は、設定の型（`physical_voxel_size=0`が整数として読まれた）で止まった。`0.0`に直した（本番のキューも）。
  - 共有学習は通った（2シーンの最後のPSNR 29.1・20.3、3分）。固定したMLPの段は、試運転のGPUメモリの上限（1.4 GB）が小さすぎて落ちた。上限を4 GBにして通った（`shared_mlp.json`に指紋が書かれる）。
  - 符号化の段（[`gsclab.models.cosa_shared`](../../src/gsclab/models/cosa_shared.py)、段階Bで使う）も、その段から学習 → 圧縮 → 復号 → 評価が通った。台帳は全体を覆い、`render_mlp`は0バイト。`decode_check`も通った（全streamで半ステップ以内、maskは一致）。
  - 本番のキューは、各ジョブのCPUのスレッドを4に絞る（試運転の共有学習は、画像の読み込みなどで約5コアを使った）。
- COLMAPの読み込みは、シーンを最初に開いたときに`sparse/0/points3D.ply`を書く（公式の3DGSの読み込みと同じ）。DL3DVの使ったシーンのフォルダに、このファイルが増える。
- 12:26、本番を開始した（tmux `e035`、[`scripts/train/queue_E035.sh`](../../scripts/train/queue_E035.sh)）。
- 15:12、S32の共有学習が終わり（8シーンの平均31.00 dB、2.7時間）、S128を始めた。
- 18:32、S128の共有学習が終わった（平均31.07 dB、3.3時間。S32より+0.08 dB）。開発用のシーンの9 run（A-R32・A-S32・A-S128 × 3シーン、各約20分）を始めた。
- 18:48〜18:52、開発用のシーンの最初の2 run（A-R32のcounterとkitchen）が、GPUメモリの上限（6 GB）で落ちた。
  - 原因：Scaffold-GSの設定（`data.data_device: cuda`）は、学習画像をGPUに置く。これらのシーンでは画像だけで約5 GBになる。counterは学習の終わり近く、kitchenは開始から1.5分で落ちた。
  - 対処：キューを止め、Scaffold-GSの段の3つの系すべてで`data.data_device=cpu`にして、最初から回し直した（18:52）。画像の置き場所だけの違いで、計算は変わらない。A0（公式の段）は画像をGPUに置いて学習したrunのまま使う。
  - 落ちたrunの出力は消した（標準出力は`logs/failed_runs/E035/`に残した。W&Bのrunは失敗として残る：[counter](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8xoo81sx)、[kitchen](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/enuwx2r5)、bonsai（止めたrun）[a5ij3bvt](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/a5ij3bvt)）。判定基準は変えていない。

## 結果


<!-- results:start -->
### 集計（`python -m gsclab.analysis.shared_render` が自動生成）

共有学習（DL3DVの8シーン、各シーンの最後のテストPSNR）：

| 共有MLP | 平均PSNR | シーンごとのPSNR | 学習（時間） |
|---|---|---|---|
| S32 | 30.997 | 36.06 / 31.09 / 33.02 / 30.12 / 30.30 / 30.76 / 27.01 / 29.63 | 2.68 |
| S128 | 31.073 | 36.17 / 31.01 / 33.03 / 30.25 / 30.42 / 30.91 / 27.14 / 29.64 | 3.25 |

開発用のシーンでのScaffold-GS 15K（テスト視点、8 bitに丸めた描画）：

| シーン | 系 | PSNR | SSIM | LPIPS | anchor | A0との差（dB） | W&B |
|---|---|---|---|---|---|---|---|
| counter | A0 | 29.027 | 0.9104 | 0.1979 | 302688 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ni6c6mz5) |
| counter | A-R32 | 25.943 | 0.8704 | 0.2491 | 282702 | -3.084 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/szaqr43j) |
| counter | A-S32 | 28.711 | 0.9067 | 0.2022 | 286781 | -0.316 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mh0w5qsj) |
| counter | A-S128 | 28.735 | 0.9083 | 0.1979 | 261771 | -0.292 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nvfvccgm) |
| kitchen | A0 | 30.899 | 0.9249 | 0.1296 | 347723 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/toqvsktl) |
| kitchen | A-R32 | 28.301 | 0.9025 | 0.1578 | 325949 | -2.598 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wp1oa311) |
| kitchen | A-S32 | 30.809 | 0.9240 | 0.1309 | 331285 | -0.091 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/k5854fpr) |
| kitchen | A-S128 | 30.779 | 0.9259 | 0.1275 | 314851 | -0.120 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2juv1t3z) |
| bonsai | A0 | 31.712 | 0.9410 | 0.1925 | 529534 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/392es1nf) |
| bonsai | A-R32 | 28.144 | 0.9106 | 0.2368 | 421340 | -3.569 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lhje5dkp) |
| bonsai | A-S32 | 31.679 | 0.9413 | 0.1914 | 462467 | -0.034 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kpax1aom) |
| bonsai | A-S128 | 31.796 | 0.9428 | 0.1873 | 409600 | +0.084 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/toozbrm9) |

3シーンの平均PSNR：A0 30.546、A-R32 27.463、A-S32 30.399、A-S128 30.437

- G35a（max(A-S32, A-S128) ≥ A0 − 0.10 dB）：不成立（-0.109 dB）
<!-- results:end -->

## 結論（2026-11-23 02:45）

- **G35a：不成立**。3シーンの平均PSNRは、A0の30.546 dBに対して、A-S128が30.437 dB（−0.109 dB）、A-S32が30.399 dB（−0.147 dB）。基準の−0.10 dBに、S128は0.009 dB届かなかった。
- 事前の規則どおり記録する：「8シーンで学んだ共有の描画MLPは、Scaffold-GSの段で0.1 dBより大きく画質を落とす」。
- 事前の規則どおり、段階B（[E038](E038_shared_render_codec.md)）は回さない。形3は閉じない。

記述（判定に使わない）：

- シーンごとの差：counterが最も悪い（S32 −0.316 dB、S128 −0.292 dB）。kitchenは−0.091・−0.120 dB。bonsaiは−0.034・**+0.084** dBで、S128はA0を上回った。
- 共有の部品を学ぶことの効果：乱数のまま固定したMLP（A-R32）は、A0より2.6〜3.6 dB低い。学んだS32はA-R32より2.5〜3.5 dB高い。描画の大部分は、DL3DVの8シーンで学んだ共有の部品で賄えている。
- 幅：S128 − S32は、+0.024・−0.030・+0.117 dB（平均+0.038 dB）。幅を4倍にした得は小さい。
- SSIM・LPIPS：S128の3シーンの平均は、SSIM 0.9257（A0 0.9254）、LPIPS 0.1709（A0 0.1733）。どちらもA0と同じか良い。落ちたのはPSNRだけである（S32は、SSIM 0.9240、LPIPS 0.1748で、少し悪い）。
- anchorの数：共有のMLPでは少ない。3シーンの平均で、S32が−8.4%、S128が−16.4%（bonsaiは−22.6%）。ただし、乱数のMLP（A-R32）も−12.7%なので、anchorが少ないこと自体は良さを意味しない。符号化の段のレートにどう効くかは、この実験では測っていない。

次の形（事前の規則の「不成立」の枝）：

- まず、シーンごとの小さな補正を足す：共有のMLP（S128）の隠れ層に、シーンごとのFiLM（γ・β）を足して学び、送る。S128で768個、fp16で1.5 KB（公式の描画MLPの14.3 KBの約1/9）。[E042](E042_shared_render_film.md)で事前登録する。
- 学習に使うシーンを増やす形と、FiLMを共有学習の中でも学ぶ形は、E042の結果を見てから決める。
