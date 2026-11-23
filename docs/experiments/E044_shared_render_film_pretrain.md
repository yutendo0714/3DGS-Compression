# E044：形3の3つ目の形 — 共有の描画MLPを、シーンごとのFiLMと一緒に学ぶ（DL3DVの8シーン、P128F）

- 作成：2026-11-23 05:43（目的・仮説・判定基準は結果を見る前に固定） / 状態：事前登録
- 位置付け：
  - 新テーマ（[RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §7）の形3（共通の特徴空間）。外部の特徴辞書（段階C）の土台として、特徴の意味をシーンをまたいで揃える。
  - [E042](E042_shared_render_film.md)は、FiLMなしで学んだ共有のMLP（E035のS128）に、開発用のシーンでだけFiLMを足す。この実験は、共有のMLPを学ぶ段から、各シーンにFiLMを持たせる。共有の部品は「シーンごとに補正される前提」で学ばれる。
  - 2026-11-23の実験の方針（§6）による。E042の結果に関係なく、独立の実験として確かめる（E042の後の予備の形ではない）。
  - E042の途中の数字（counterでFiLMが+0.19 dB戻した、kitchenでは+0.02 dB）は、この実験を設計する前に見ている。この実験の仮説と基準は、それを見てから決めたものとして、ここに記す。
- 開発用のシーン：counter・kitchen・bonsai（§7）。

## 方法

- 共有の学習：[`gsclab.models.scaffold_shared_pretrain`](../../src/gsclab/models/scaffold_shared_pretrain.py)に`pretrain.film=true`。
  - E035のS128と同じ設定：DL3DVの同じ8シーン、隠れ層128、各シーンは公式のScaffold-GS 15K、シーンは1 iterationずつ交代、`physical_voxel_size: 0`、画像はCPU、seed 0、`init_seed` 0。
  - 違いは1つ：各シーンが自分のFiLM（隠れ層のγ・β、[`film_render`](../../src/gsclab/models/film_render.py)）を持ち、そのシーンのMLPの学習率の予定で学ぶ。共有のMLPは、共有のAdamで学ぶ（E035と同じ）。保存するのは共有のMLPだけ（各シーンのFiLMの動きは記録する）。
- 段階A：[`gsclab.models.scaffold_film`](../../src/gsclab/models/scaffold_film.py)。学んだ共有のMLP（P128F、固定）に、開発用の各シーンのFiLM（恒等から）を足して、公式のScaffold-GS 15K。`data.data_device=cpu`、seed 0。E042のA-S128Fと同じ形で、共有のMLPだけが違う。
- 段階B：[`gsclab.models.cosa_shared_film`](../../src/gsclab/models/cosa_shared_film.py)。公式のfloatのCOSAで、描画MLPはP128F（固定、送らない）＋シーンのFiLM（段階Aから引き継ぎ、符号化の段でも学び、fp16で送る、1,536 B）。段階Aのcheckpointから始める。
- 系：

  | 系 | 中身 | run |
  |---|---|---|
  | O0 | 公式のfloat | E023（seed 0）、[E043](E043_two_seeds.md)（seed 1） |
  | SBF | S128（FiLMなしで学んだ）＋開発用のシーンでだけ学ぶFiLM | E042の段階B（seed 0）、E043（seed 1） |
  | **SBP** | P128F（FiLMと一緒に学んだ）＋シーンのFiLM | **新規**：段階A 3 run、段階B 3シーン × 3レート × seed 0・1 = 18 run |

- seedは符号化の段だけを変える（E043と同じ）。段階Aと共有の学習はseed 0。
- 実装の確認：`pretrain.film`を切ると、共有の学習はE035と同じ（コードの分岐で確かめる）。入れると、各シーンのMLPの群は、そのシーンのFiLMだけを持つ。段階A・Bの部品は、E042のテストで確かめた（[`tests/test_gsclab.py`](../../tests/test_gsclab.py)）。
- 試運転（キューの最初）：DL3DVの2シーン・解像度1/4・各300 iterの共有学習（FiLMあり）→ counterの段階A（解像度1/4、600 iter）→ 段階B（600 iter、λ0.002）。台帳と`decode_check`が通ることを確かめてから、本番に進む。

## 判定基準（事前固定）

- 指標は、E023・E042と同じ：実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS。3シーンの平均曲線どうしのBD-rate（PCHIP、共通区間）。2 seedの平均曲線（各点を2 seedで平均）で判定する（§6）。
- **H44（主）**：SBP vs O0で、PSNRのBD-rate ≤ +1%（E038のH38・E042のH42と同じ非劣性の幅）。
- **H44-P（副）**：SBP vs SBFで、PSNRのBD-rate ≤ −0.5%、かつSSIM・LPIPSのBD-rate ≤ 0（共有の学習でFiLMを学ぶことの効果）。
- 判定は、比べる系の18 run（2 seed × 9）が揃った時点で行う。外れ値は除外しない。

判定：

- H44成立 → 「FiLMと一緒に学んだ共有の描画MLPで、特徴の空間をシーンをまたいで揃えても、レートと画質はほとんど落ちない」と記録する。
- H44-P成立 → 「共有の描画MLPは、シーンごとのFiLMと一緒に学ぶほうがよい」と記録し、段階C（共通の特徴空間の上の外部の特徴辞書）の土台にP128Fの形を使う。
- 不成立 → 記述の数字で、損の出どころ（Scaffold-GSの段の画質、特徴のビット、anchorの数）を分けて記録する。形3は閉じない（学習に使うシーンを増やす、幅を変える）。

記述（判定に使わない）：

- 段階A：シーンごとのPSNR・SSIM・LPIPS・anchorの数（A0・A-S128・A-S128Fと並べる）。FiLMが恒等からどれだけ動いたか。
- 共有の学習：DL3DVの各シーンの最後のPSNR（E035のS128と並べる）と、各シーンのFiLMの動き。
- 段階B：seedごと・シーンごとのBD-rate、streamごとのバイト、SB（E038）との比較。

## 実行

- tmux `e044`、[`scripts/train/queue_E044.sh`](../../scripts/train/queue_E044.sh)：試運転 → 共有の学習（9.0 GB、落ちたら11.0 GB）→ 段階Aの3 run（各6.0 GB）→ 段階Bのseed 0の9 run → seed 1の9 run（λ0.002、0.008、0.0006の順。各O0の見積もり＋1 GB、落ちたら+1.5 GB）。
- 順番は[`configs/gpu_order.txt`](../../configs/gpu_order.txt)。

## 経過

- 05:47〜05:55、試運転が通った（GPUの順番を待たずに、短いprobeとして回した。上限2.8 GB）。
  - FiLMつきの共有の学習（DL3DVの2シーン・解像度1/4・各300回）：ピーク0.45 GiB。各シーンのFiLMは動いた（γ − 1のRMS 0.02〜0.08）。
  - counterの段階A（解像度1/4、600回）：ピーク1.23 GiB。段階B（600回）：ピーク1.60 GiB、台帳の描画MLPはちょうど1,536 B、`decode_check`は全streamで半ステップ以内・maskは一致。
- 2026-11-23 05:57、キューを入れた（tmux `e044`）。順番は[`configs/gpu_order.txt`](../../configs/gpu_order.txt)。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.shared_render_film_pretrain` が自動生成）

共有の学習（DL3DVの8シーン、各シーンの最後のテストPSNR）：

| 共有MLP | 平均PSNR | シーンごとのPSNR | 学習（時間） |
|---|---|---|---|
| S128（E035） | 31.073 | 36.17 / 31.01 / 33.03 / 30.25 / 30.42 / 30.91 / 27.14 / 29.64 | 3.25 |
| P128F | — | — | — |

段階A：開発用のシーンでのScaffold-GS 15K（テスト視点、8 bitに丸めた描画）：

| シーン | 系 | PSNR | SSIM | LPIPS | anchor | A0との差（dB） | W&B |
|---|---|---|---|---|---|---|---|
| counter | A0 | 29.027 | 0.9104 | 0.1979 | 302688 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ni6c6mz5) |
| counter | A-S128 | 28.735 | 0.9083 | 0.1979 | 261771 | -0.292 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nvfvccgm) |
| counter | A-S128F | 28.921 | 0.9101 | 0.1949 | 262303 | -0.106 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lh11jyq7) |
| counter | A-P128F | — | — | — | — | — | |
| kitchen | A0 | 30.899 | 0.9249 | 0.1296 | 347723 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/toqvsktl) |
| kitchen | A-S128 | 30.779 | 0.9259 | 0.1275 | 314851 | -0.120 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2juv1t3z) |
| kitchen | A-S128F | 30.800 | 0.9264 | 0.1260 | 316768 | -0.100 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/vz2y2vh8) |
| kitchen | A-P128F | — | — | — | — | — | |
| bonsai | A0 | 31.712 | 0.9410 | 0.1925 | 529534 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/392es1nf) |
| bonsai | A-S128 | 31.796 | 0.9428 | 0.1873 | 409600 | +0.084 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/toozbrm9) |
| bonsai | A-S128F | — | — | — | — | — | |
| bonsai | A-P128F | — | — | — | — | — | |

3シーンの平均PSNR（記述）：A0 30.546、A-S128 30.437

段階B（COSAのfloat、2 seedの平均曲線。runの数：SBP seed 0 0/9・seed 1 0/9、O0 seed 1 0/9、SBF seed 0 0/9・seed 1 0/9）：

| 比較 | seed 0：PSNR / SSIM / LPIPS | seed 1 | 2 seedの平均曲線 | 判定 |
|---|---|---|---|---|
| H44：SBP vs O0（PSNR BD ≤ +1%） | — | — | — | 揃ってから |
| H44-P：SBP vs SBF（PSNR BD ≤ -0.5%、SSIM・LPIPS ≤ 0） | — | — | — | 揃ってから |

<!-- results:end -->
