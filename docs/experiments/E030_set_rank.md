# E030：Set-R（1）— 描画MLPの出力の行を、slotの番号ではなく、anchorの中のoffsetの順位で割り当てる（段階A＝Scaffold-GSの段の画質の関門）

- 作成：2026-11-18 12:29（目的・仮説・判定基準は結果を見る前に固定） / 状態：完了（2026-11-18 15:49、**G30a成立** → 段階Bを別のノートで設計する）
- 位置付け：
  - Setの上限（[E002](E002_pilot0_headroom.md)・[E010](E010_headroom_vs_rate.md)）は2つある。
    - slotのラベルの情報 H(pattern) − H(K)：全体の1.5〜1.9%。
    - 順序の情報の上限 Σlog₂(K!)：全体の0.5〜1.7%。
    - どちらも低レートほど大きい（deep_blendingの最低レートで、合わせて6%台）。
  - 公式のrendererは、slotの番号kをラベルとして使う。offset kは、不透明度・色・共分散のMLPの出力の行kと組になる。
    - そのため、どのslotが残ったか（maskのパターン）と、offsetの並び（slotの順）を送る必要がある。
  - これまでの形：
    - slotの番号を使わない共有のヘッドは、Scaffold-GSの段で0.4〜0.7 dB失った（[E014](E014_set_training.md)・[E015](E015_set_uniform_init.md)・[E017](E017_set_swap.md)）。
    - maskを描画MLPの不透明度から予測する形は、maskのビットを0.9%しか減らさなかった（2026-11-14の探索、`gsclab.probes.mask_renderer`）。
  - 残る候補がSet-Rである（[2026-11-14](../research_log/2026-11-14_orbit_generality.md)・[2026-11-17](../research_log/2026-11-17_orbit_gauge_family.md)のメモ）。
    - MLPの行ごとの出力（行ごとの重み）は残す。行を、anchorの中でのoffsetの順位に対応させる。
    - 順位は、復号したoffsetだけから決まる。
  - 11/17のメモでは、Orbitの評価（E023）とReCo-Sの判定（E022）の後に回すとした。E022の判定は済んだ。E023は数日かかり、この関門はGPUで1時間かからない。そのため、E023の横で回す。
- 段階A（このノート）：Scaffold-GSの段（15K）で、順位のrendererが公式と同じ画質に届くかを確かめる。
  - 心配なのは、offsetが動いて順位が入れ替わると、その2つのGaussianの属性が不連続に変わること。
  - 届かなければ、この形のSet-Rは画質で止まる。
  - 届いたら、段階B（COSAの段）を別のノートで設計する。段階Bでは、残ったoffsetの中での順位をラベルにし、maskを個数だけで送り、offsetを順位の順で送る。

## 方法

- 順位のrenderer（[`gsclab.models.scaffold_rank`](../../src/gsclab/models/scaffold_rank.py)、ラベルは[`gsclab.models.rank_labels`](../../src/gsclab/models/rank_labels.py)）：
  - 公式のScaffold-GSの段（`scaffold.train`）と同じ。違いは、MLPの出力の行の割り当てだけ。
  - 各anchorのK = 10個のoffsetを、世界座標での変位（offset × scaling[:3]）を決まった方向u = (1, √2, √3)/√6に射影した値で並べる。同点（初期値のoffsetはすべて0）は、slotの番号順にする。
  - 順位rのoffsetが、MLPの出力の行rを使う。
  - そのため、描画はanchorのoffsetの集合だけで決まる（slotを入れ替えても、同じGaussianの集合を描く）。
  - 新しいパラメータはない。densificationの統計は、offsetごとのまま。
  - COSAの等方的なoffsetの座標でも、変位の向きは同じなので、順位は同じになる（段階Bへそのまま渡せる）。
- 対象：playroom、seed 0、Scaffold-GS 15K、1 run。`data.data_device=cpu`（E015と同じ）。出力は`outputs/scaffold15k_rank/deep_blending/playroom`。
- 実装の確認（テスト）：
  - offsetがすでに順位の順に並んでいれば、出力は公式のrendererと完全に一致する。
  - anchorのslotを入れ替えても、同じGaussianの集合を描く（公式のrendererは変わる）。
  - 同点はslotの番号順。正のスケールを軸ごとにかけ直しても（変位が同じなら）、順位は変わらない。

## 判定基準（事前固定）

- **G30a（関門）**：テストPSNR ≥ **30.944 dB**（公式のScaffold-GS 15K、31.044 dB − 0.10 dB。E015のG15a、E017のG17aと同じ）。
- 成立 → 段階Bを別のノートで設計して事前登録する。
- 不成立 → 「順位のrendererは、Scaffold-GSの段で画質に届かない」と記録し、この形のSet-Rは閉じる。
- 記述（判定に使わない）：
  - SSIM、LPIPS、anchor数（公式222,434）、学習の秒数。
  - 最後のcheckpointで、順位がslotの番号と違うoffsetの割合。順位のラベルが実際に働いたかの確認になる。公式のcheckpointでは88.9%（でたらめな順なら90%）。

## 実行

- tmux `e030`、[`scripts/train/queue_E030.sh`](../../scripts/train/queue_E030.sh)：`gsclab.jobs scaffold --dataset deep_blending --scenes playroom --scaffold rank --exp E030 --overrides data.data_device=cpu`。終わったら`gsclab.analysis.set_rank`で表を更新する。
- E023のプールとE029の調査の横で回す。
  - E029の調査が走っていないときに、プールの予約とGPUの使用量の両方に8 GBを足して21.5 GB以内なら始める（`gsclab.gpuroom`、30秒あけて2回確かめる）。
  - 走っている間は、`logs/gpu_reservations/e030.json`に8 GBを予約する。E029の調査は、`gsclab.gpuroom`でこの予約も数える。プールは、このrunを外部の6.5 GBとして数える。
  - 学習のプロセスのGPUメモリは、カードの0.33（約7.9 GB）を上限にする。超えると、共有メモリにあふれる代わりに、メモリ不足で止まる。

## 結論（2026-11-18 15:52）

- **判定：G30a成立**（事前規則）→ 段階B（COSAの段）を、別のノートで設計して事前登録する。
  - 順位のラベルのScaffold-GS 15K（playroom、seed 0）：テストPSNR **30.977 dB**。関門は30.944 dB（公式31.044 dB − 0.10 dB）。
  - W&B：[E030 scaffold_rank](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/s89joo4m)。15:17に始まり、15:49に終わった（学習1,809秒、E023の2本と並行）。
- 記述（判定に使わない）：

  | | 順位のラベル | 公式 | 差 |
  |---|---|---|---|
  | PSNR | 30.977 dB | 31.044 dB | −0.067 dB |
  | SSIM | 0.9098 | 0.9110 | −0.0012 |
  | LPIPS | 0.2662 | 0.2625 | +0.0037 |
  | anchors | 171,547 | 222,434 | −22.9% |

  - 最後のcheckpointで、offsetの89.1%は、順位がslotの番号と違った（公式のcheckpointは88.9%、でたらめな順なら90%）。順位のラベルは実際に働いており、その上で画質が保たれた。
  - slotの番号を使わない共有のヘッドは、どの出発点からでも0.4〜0.7 dB失った（E014・E015・E017。E015はこの段で29.586 dB）。行ごとの重みを残して、行をoffsetの順位に結ぶ形では、損は0.07 dBにとどまった。
  - anchorは公式より23%少ない。画質が少し下がったのか、成長が変わったのかは、この1 runでは分けられない。
- 段階Bで確かめること：
  - COSAの段では、maskが学習で変わる。残ったoffsetの中での順位をラベルにすると、maskが切り替わるたびに、同じanchorのほかのoffsetの行が入れ替わる。この揺れで画質が保てるか。
  - 符号化の側の得：有効なoffsetを順位の順にslotの先頭へ詰めれば、maskのパターンは「先頭からK個」だけになる。公式の符号器は、パターンの頻度表のまま、H(K)の費用になる（E014・E017のS2では見積もりどおりmaskの費用が半分以下になった）。offsetの確率モデルは、順位ごとの分布（順序統計量）を学べる。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.set_rank` が自動生成。playroom、seed 0、Scaffold-GS 15K）

| renderer | PSNR | SSIM | LPIPS | anchors | 学習の秒数 | 順位がslotの番号と違うoffset | W&B |
|---|---|---|---|---|---|---|---|
| 順位のラベル（E030） | 30.977 | 0.9098 | 0.2662 | 171,547 | 1,809 | 89.1% | [W&B](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/s89joo4m) |
| 公式（E000） | 31.044 | 0.9110 | 0.2625 | 222,434 | 454 | 88.9% | [W&B](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0f75y5j8) |
| slot無しの共有ヘッド＋uniform初期化（E015、参考） | 29.586 | 0.8943 | 0.3044 | 107,138 | 2,168 | 89.9% | [W&B](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1jyrlnp8) |

- G30a（テストPSNR ≥ 30.944 dB）：**成立** → 段階B（COSAの段）を別のノートで設計する

<!-- results:end -->
