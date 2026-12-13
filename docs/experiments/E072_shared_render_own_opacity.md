# E072：形3の4つ目の形 — 不透明度のMLPだけをシーン自身のもの（学んで送る）に戻し、共分散と色のMLPは共有（S128）＋シーンのFiLMのままにする（SBO）

- 作成：2026-12-13 09:04（目的・仮説・判定基準は、この実験のrunを1本も回す前に固定） / 状態：事前登録
- 位置付け：
  - 新テーマ（[RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §7）の形3（共通の特徴空間）。外部の特徴辞書（段階C）の土台として、特徴の意味をシーンをまたいで揃える。
  - [E042](E042_shared_render_film.md)のH42は不成立だった（12-13 08:50）。SBF（E035の共有の描画MLP S128を3つとも固定し、シーンのFiLMを足す）は、O0（公式のfloat）より、同じPSNRで約3割大きい（PSNRのBD-rate +32.47%、BD-PSNR −0.326 dB）。
  - E042の事前の規則で記録した損の出どころ（記述）：
    - 損の95%はビットから来る。同じλでのPSNRは、ほぼ同じ（9本の平均−0.016 dB）。
    - サイズの差の85%は、maskの確定で残したoffsetの数（O0の1.72〜2.07倍）から来る。特徴の1つあたりのビットは、SBFのほうが少し少ない。
    - 探り（[`slot_usage`](../../src/gsclab/analysis/slot_usage.py)）では、共有の不透明度のMLP（＋FiLM）が、レートのない段階Aから、薄くて小さいGaussianを多く使う。
      - 一度も描かれない枠は、公式のMLP（A0）で66〜77%、A-S128Fで33〜44%。
      - 符号化の段の後も、9本すべてで、0.58〜0.73倍の不透明度のGaussianを1.36〜2.15倍描く。
      - maskで切った枠は、共有のMLPに通すと33〜66%の視点で生きている（O0では9〜41%）。O0ではMLP自身が枠を消すが、SBFではCOSAのmaskが消している。
  - この実験は、この読み（損の主な原因は、共有の不透明度のMLPの描き方である）を、直接確かめる。不透明度のMLPだけを、シーン自身のもの（公式の形と初期化から、シーンで学び、送る）に戻す。共分散と色のMLPは、E042と同じ共有のS128＋シーンのFiLMのままにする。
    - 読みが正しければ、残すoffsetの数がO0に近づき、SBFの損の大部分が消える。
    - 読みが外れれば、損は共分散と色のMLP（描くGaussianが小さい）か、特徴の側から来る。
  - 共通の特徴空間：共分散と色のMLPの1層目は、全シーンで共有のままである。特徴の意味は、この2つのMLPを通して共通のまま残る。不透明度のMLPだけは、シーンが特徴を自由に読む。
  - 送る量：不透明度のMLP（公式、隠れ層32）は1,514個で、fp16で3,028 B。FiLMは2つのMLPで512個（1,024 B）。描画MLPの成分は4,052 B（SBFは1,536 B、O0は14,300 B）。
  - 上からの見方（[研究ログ](../research_log/2026-12-13_e042_h42.md)）：
    - feed-forwardの3DGS（シーンをまたいで共有するネットワーク）でも、Gaussianが余ることが問題になっている（AnyPrune、BudSplat）。
    - POPは、不透明度がほぼ0のGaussianにも勾配が届き続けるので、薄いGaussianが残る、と説明している。
  - 研究ログで挙げた3つの候補のうち、原因を直接確かめられる形を最初にする。不透明度を寄せる損失（候補2）と、共有の学習での数の圧力（候補3）は、この結果で設計を決める。
- 開発用のシーン：counter・kitchen・bonsai（§7）。

## 方法

- 段階A：[`gsclab.models.scaffold_film_own`](../../src/gsclab/models/scaffold_film_own.py)（新規）。
  - 設定：E042のA-S128Fと同じ（公式のScaffold-GS 15K、`data.data_device=cpu`、seed 0、`shared.mlp`＝E035のS128、`shared.film=true`）に、`shared.own=opacity`を足す。
  - 不透明度のMLP：公式の形（隠れ層32）と公式の初期化。A0と同じく、シーンで学ぶ。
  - 共分散と色のMLP：S128（固定）＋FiLM（恒等から。そのMLPの公式の学習率の予定で学ぶ）。A-S128Fと同じ。
  - checkpointは公式の形（`*_mlp.pt`、traceしたmodule）。`shared_mlp.json`には、セットの指紋、自身のMLPの名前（`own`）、共有した2つのMLPだけの指紋（`parts_fingerprint`）、FiLMの動きを書く。
- 段階B：[`gsclab.models.cosa_shared_film_own`](../../src/gsclab/models/cosa_shared_film_own.py)（新規）。
  - 公式のfloatのCOSAで、`model.shared_mlp`＝S128、`model.shared_film=true`、`model.shared_own=opacity`。段階Aのcheckpointから始める。
  - 不透明度のMLP：符号化の段でも学び、O0と同じくfp16で送る。
  - 共分散と色のMLP：S128（固定、送らない）＋FiLM（学び、fp16で送る）。
  - 設定はO0・SBFと同じ（`config/codec30k_mipnerf360.yaml`）。
- 系：

  | 系 | 描画MLP | run |
  |---|---|---|
  | O0 | 3つとも公式（シーンで学び、送る） | [E023](E023_orbit_heldout.md)（seed 0）、[E043](E043_two_seeds.md)のpart b（seed 1） |
  | SBF | 3つともS128＋FiLM | E042の段階B（seed 0）、E043のpart b（seed 1） |
  | **SBO** | 不透明度は公式（シーンで学び、送る）、共分散と色はS128＋FiLM | **新規**：段階A 3 run、段階B 3シーン × 3レート × seed 0・1 = 18 run |

- seedは、符号化の段だけを変える（`train.seed`、E043・E044と同じ）。段階Aはseed 0。
- λ = 0.0006・0.002・0.008（O0・SBFと同じ）。
- 実装の確認（テスト、[`tests/test_gsclab.py`](../../tests/test_gsclab.py)）：
  - 段階A：不透明度のMLPは公式のもの（FiLMなし、学ぶ）である。共分散と色はS128＋FiLMで、始めは共有のMLPと同じ出力になる。勾配は、不透明度のMLPとFiLMにだけ届き、共有の重みには届かない。traceしたcheckpointが、3つを符号化の段のモデルへ運び、同じ出力になる。
  - 段階B：送るのは、不透明度のMLPと2つのFiLMだけである（台帳の`render_mlp`は、その数の2倍）。復号器は、共有の2つを設定から作り、残りをファイルから読む。共有の2つの指紋は、学習の前後で変わらない。
- 試運転（キューの最初、counter、解像度1/4）：段階Aを600回 → そこから段階Bを600回（λ0.002、maskの確定を400回に早める）。学習 → 圧縮 → 復号 → 評価が通り、台帳と`decode_check`が通ることを確かめてから、本番に進む。判定には使わない。

## 判定基準（事前固定）

- 指標：E042・E044と同じ。実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS。
- 曲線：各点（シーン・λ）を2 seedで平均し、3シーンの平均曲線を作る（[`gsclab.analysis.two_seeds`](../../src/gsclab/analysis/two_seeds.py)の`bd`。PCHIP、共通区間）。
- 対の比べ（`two_seeds.paired`）：同じシーン・λ・seedの点の組（3 × 3 × 2 = 18組）ごとに、d = ΔPSNR − k ln(サイズ比)。kは参照の系の曲線（同じシーン・seed）の局所の傾き。18組の平均・SE・1組を抜いた平均の最小を使う。
- **H72-M（主、仕組み）**：SBO vs SBFで、次の両方が成り立つ。
  1. PSNRのBD-rate ≤ −10%（SBFの約+32%の損のうち、4割ほど以上が消えることに当たる）。
  2. 対の比べが、ノイズを考えた条件を満たす（`two_seeds.noise_aware`：平均 > 2 SE、かつ、どの1組を抜いても平均 > 0）。
- **H72（主、非劣性）**：SBO vs O0で、次の両方が成り立つ。
  1. PSNRのBD-rate ≤ +1%（E038のH38、E042のH42、E044のH44と同じ非劣性の幅）。
  2. 対の比べで、SBOが見える差で劣らない：平均 + 2 SE ≥ 0。
- 判定は、比べる系の18 runが揃った時点で行う（SBOの18本、O0とSBFのseed 1はE043のpart b）。外れ値は除外しない。

判定：

- H72-MとH72が成り立つ → 「損の主な原因は、共有の不透明度のMLPだった。不透明度だけをシーンに戻せば、共分散と色のMLPで揃えた共通の特徴空間は、レートと画質をほとんど落とさない」と記録する。段階C（この形の共通の特徴空間の上で、送らない共有の確率モデルと特徴の辞書を使う形）を、別のノートで設計する。
- H72-Mだけが成り立つ → 「不透明度のMLPは損の大きな部分を説明するが、全部ではない」と記録する。残りの出どころ（共分散と色が作る小さなGaussian、特徴の数）を、下の記述の数字で分ける。次の形は、それで決める（共分散のMLPもシーンに戻す形、または、共有の学習に数の圧力を入れる形）。
- H72-Mが成り立たない → 「損の主な原因は、不透明度のMLPではない」と記録する。共分散と色のMLPと、特徴の側を、記述の数字で調べる。形3は閉じない。

記述（判定に使わない）：

- 段階A：シーンごとのPSNR・SSIM・LPIPS・anchorの数（A0・A-S128Fと並べる）。FiLMの動き（MLPごとのγ − 1とβのRMS）。`slot_usage`（一度も描かれない枠の割合、描かれるGaussianの数・不透明度・大きさ）。
- 段階B：
  - seedごと・シーンごとのBD-rate、BD-PSNR、SSIMとLPIPSのBD-rate。
  - λごとの対の比べ（6組ずつ）。
  - 同じλでのサイズとPSNRの差、streamごとのバイト。maskの確定で残したanchorとoffsetの数（O0とSBFに対する倍率）。
  - O0に対する損の出どころ：dの画質の分とビットの分、offsetと特徴の数の分と1つあたりの分（[`shared_render_film_desc`](../../src/gsclab/analysis/shared_render_film_desc.py)と同じ定義）。
  - 最後のモデルの`slot_usage`。

## 実行

- tmux `e072`、[`scripts/train/queue_E072.sh`](../../scripts/train/queue_E072.sh)：試運転 → 段階Aの3 run（各6.0 GB）→ 段階Bのseed 0の9 run → seed 1の9 run（λ0.002、0.008、0.0006の順、各3シーン）。
  - メモリ：E042の段階Bと同じ（counter 7.8、kitchen 9.0、bonsai 9.6 GB）。止まったら、1.5 GB足して1回だけやり直す。
  - 各codecのrunでは、台帳の成分の合計が`scene.bin`と一致すること（`gsclab.launch`）と、`decode_check`を確かめる。
- GPUの順番（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)）：E071の後に、E043のpart b、この実験の順で置く。
  - E043のpart b（O0とSBFのseed 1）を前に動かす。理由は2つ。
    - E043の規則は、各部分のseed 1を、同じ組のseed 0の実験のすぐ後に回すことである。SBFのseed 0（E042）は、12-13 08:44にそろった。
    - O0のseed 1は、形3の2 seedの判定の参照である（E043のH42、E044のH44、この実験のH72）。
  - E071（最終の評価）は、12-11の理由のまま、前に置く。
  - この実験を、E044（共有の学習の中でFiLMも学ぶ）より前に置く。この結果は、E044の結果を読むとき（P128Fでも同じ描き方になるか）の材料になる。E044の設計と基準は変えない。
- 費用の見込み：段階A 3本（各約1時間）＋段階B 18本（各約3時間）で、約57 GPU時間。

## 経過

- 2026-12-13 09:02、実装の確認のテストが通った（新しい2つ：`test_scaffold_film_own_keeps_the_scenes_opacity_mlp_and_carries_it_to_the_codec`、`test_cosa_shared_film_own_sends_the_own_mlp_and_the_films_and_the_decoder_reads_them`。E042・E035の関係するテスト6つも通った）。
  - 新しいモジュール：[`partial_shared`](../../src/gsclab/models/partial_shared.py)、[`scaffold_film_own`](../../src/gsclab/models/scaffold_film_own.py)、[`cosa_shared_film_own`](../../src/gsclab/models/cosa_shared_film_own.py)、集計の[`shared_render_own`](../../src/gsclab/analysis/shared_render_own.py)。
  - 既存のモジュールの挙動は変えていない（`gsclab.jobs`に`s128fo`と`shared_film_own`を、`two_seeds`にSBOの系を足しただけ）。
- 2026-12-13 09:04、GPUの順番を、E071の後にE043のpart b、この実験の順で入れた（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)）。
- 2026-12-13 09:04:49、キュー（tmux `e072`）を始めた。最初は試運転で、GPUの空きを待っている（いまは、E069の2本、E070、E071の試運転で、取り分の20 GBが埋まっている）。

## 結論

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.shared_render_own` が自動生成）

段階A：開発用のシーンでのScaffold-GS 15K（テスト視点、8 bitに丸めた描画）：

| シーン | 系 | PSNR | SSIM | LPIPS | anchor | A0との差（dB） | FiLMのRMS（γ − 1, β：共分散 / 色） | W&B |
|---|---|---|---|---|---|---|---|---|
| counter | A0 | 29.027 | 0.9104 | 0.1979 | 302688 |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ni6c6mz5) |
| counter | A-S128F | 28.921 | 0.9101 | 0.1949 | 262303 | -0.106 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lh11jyq7) |
| counter | A-S128FO | — | — | — | — | — | | |
| kitchen | A0 | 30.899 | 0.9249 | 0.1296 | 347723 |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/toqvsktl) |
| kitchen | A-S128F | 30.800 | 0.9264 | 0.1260 | 316768 | -0.100 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/vz2y2vh8) |
| kitchen | A-S128FO | — | — | — | — | — | | |
| bonsai | A0 | 31.712 | 0.9410 | 0.1925 | 529534 |  |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/392es1nf) |
| bonsai | A-S128F | 32.044 | 0.9446 | 0.1842 | 409173 | +0.332 |  | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mqcr3pjg) |
| bonsai | A-S128FO | — | — | — | — | — | | |

3シーンの平均PSNR（記述）：A0 30.546、A-S128F 30.588

段階B（COSAのfloat。runの数：SBO seed 0 0/9・seed 1 0/9、SBF seed 0 9/9・seed 1 0/9、O0 seed 0 9/9・seed 1 0/9）：

| 比較 | seed 0のBD：PSNR / SSIM / LPIPS | seed 1 | 2 seedの平均曲線 | BD-PSNR（2 seed） | 対の比べ（18組） | 判定 |
|---|---|---|---|---|---|---|
| H72-M：SBO vs SBF（PSNR BD ≤ -10%、対の比べが平均 > 2 SEかつ1組を抜いても > 0） | — | — | — | — | — | 揃ってから |
| H72：SBO vs O0（PSNR BD ≤ +1%、対の比べが平均 + 2 SE ≥ 0） | — | — | — | — | — | 揃ってから |

<!-- results:end -->
