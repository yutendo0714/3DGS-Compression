# E014：Set-T — slot無しのrendererと、決まった順序でのslotの詰め直し（Setの学習版の最初のPilot）

- 作成：2026-11-08 05:25（目的・仮説・判定基準は結果を見る前に固定） / 状態：実行中（tmux `e014`、E013と並行）
- W&B：group `E014`
- 位置付け：Setの**学習を伴う最初の検証**。提案書 [SET_COSA.md](../proposals/COSA_GS_Research_Proposals_2026-10-15/designs/SET_COSA.md) の §2（slot無しの共有ヘッド）と §4（復号器が再現できる決まった順序）を、公式COSAの学習ループと圧縮形式のまま実装した。
- 前提：
  - [E010](E010_headroom_vs_rate.md)では、Setの上限（slotラベル＋順序の情報）が低レートほど大きく、playroomで2.6%（λ=0.001）〜6.1%（λ=0.016）だった。
  - Orbit-T（[E012](E012_orbit_training_replicates.md)）と同じ基準（公式float、3 seed）で比べる。

## 方法

実装：[`gsclab.models.scaffold_set`](../../src/gsclab/models/scaffold_set.py)（Scaffold-GS 15Kの段）と [`gsclab.models.cosa_set`](../../src/gsclab/models/cosa_set.py)（コーデックの30Kの段）。どちらも公式のサブクラスで、学習ループは公式のまま。

- **slot無しのrenderer**：
  - 公式の、slotごとに出力を持つ3つのMLPの代わりに、次の2段を使う。
    - anchorごとに1回だけ計算する段：h = ReLU(W [f, v, d])（幅64）
    - 全slotで共有するGaussianのヘッド：(不透明度, 色, スケール, 回転) = MLP([h, φ(o_k)])（幅64）
  - offsetの埋め込みは φ(o) = [o, sin(2ʲπo), cos(2ʲπo)]、j = 0, 1。
  - Gaussianの属性がoffsetについて回るので、描画されるGaussianの集合はslotの番号に依存しない。テストで確認した。
  - 送るのはこの新しいMLPだけ（パラメータ数は公式とほぼ同じ）。
- **Scaffold-GSの段からslot無しで学習する**：
  - 最初は、学習済みのScaffold-GSのslot MLPから出力を真似させる初期化（蒸留）を試した。しかし、学習開始時の訓練PSNRが19.96 dBにとどまった（公式は33.99 dB）。slotごとのMLPを前提に学習された特徴とoffsetは、共有ヘッドでは読めない。提案書のA1（特徴を固定したままでの描画パリティ）は成り立たないので、この形はとらない。
  - 代わりに、Scaffold-GSの15K（SfMの点からの学習と、anchorの成長・枝刈り）も、slot無しのrendererで公式と同じ予算で学習する。
  - ヘッドには、COSAが読み込み時に換算する等方スケールのoffset（o·s_xyz / max s_xyz）を入れる。こうすると、コーデックの段への受け渡しが一致する（試運転で、Scaffold 1500 iterの26.21 dBに対し、コーデックの段の200 iter後が26.10 dB）。
- **決まった順序でのslotの詰め直し**（S2だけ）：
  - 最後のmask枝刈り（25K）のあと、500 iterごとと圧縮の直前に、各anchorの有効なGaussianをslot 0..K−1へ詰め直す。順序は量子化したoffsetの辞書式（x, y, z）。Adamの状態も一緒に動かす。
  - 符号化されるmaskのパターンは「K個」だけを表すようになる（slotラベルの情報が消える）。slotごとのoffsetの確率モデルは、順序統計量を学習する。
  - 復号器は変えない。slot 0..K−1を復号すればよく、rendererは順序を気にしない。
- 実装確認：短い試運転（slot無しのScaffold 1500 iter、コーデック800 iter・200 iter）を一時出力で行い、性能の判断には使わない。テストは次の2つ。
  - slotの並べ替えで描画が変わらないこと、詰め直しで描画が変わらず有効なslotが先頭に並ぶこと
  - スイッチを切ると公式と同じになること

### 系

| 記号 | Scaffold-GS 15K | コーデック30K |
|---|---|---|
| O0 | 公式 | 公式float。E012の3 seedをそのまま使う |
| S1 | slot無し | `model.set_renderer=true`（rendererの変更だけ） |
| S2 | slot無し | `model.set_renderer=true model.set_canonical_order=true`（Set-Tの本体） |

- シーン：deep_blending/playroom。λ = 0.001、0.004、0.016。
- seed：コーデックの段で0と1。Scaffold-GSの段はseed 0の1本を全runで共有する。O0の3 seedも、公式Scaffold（seed 0）の1本を共有している。
- 計：slot無しのScaffold 1本＋コーデック12本。E013と並行して3本目のジョブとして回す。投入順は、Scaffold → S2 seed 0（λ=0.016、0.004、0.001） → S1 seed 0 → seed 1。

## 評価

- E012と同じ：
  - 実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS。
  - seedの平均で作った3点曲線どうしのBD-rate。
  - seedのブートストラップ（2000回、乱数seed 0）の5〜95パーセンタイル。
- 記述のみ：
  - slot無しのScaffold-GS 15Kのテスト画質。公式は31.044 dB、SSIM 0.9110、LPIPS 0.2625、222,434 anchors。
  - maskのstreamのbits/anchor、offsetのbits/active Gaussian、K（有効Gaussian数）の分布、Gaussianの総数。

## 仮説と判定基準（事前固定）

- **H14（Set-Tは公式COSAより良い）**：S2 vs O0について、次の3つをすべて満たす。
  - 平均の曲線どうしのPSNRのBD-rateが −5%以下。
  - ブートストラップの95パーセンタイルが0未満。
  - SSIMとLPIPSのBD-rateがともに0以下。
- 記述のための分解（判定に使わない）：
  - S1 vs O0：rendererを変えた効果。
  - S2 vs S1：詰め直し（符号化）の効果。予想では、maskのstreamがH(pattern)からH(K)へ減り、全体の1〜3%。

判定：

- H14成立 → Set-TをG3（3シーン×3レート）へ進める。
- H14不成立だが、S2 vs O0のPSNR・SSIM・LPIPSのBD-rateがすべて0以下 → 「小さい改善」と記録する。Orbit-Tとの組み合わせ（対象が重ならない：Orbitは特徴とlatent、Setはmask・offsetとrenderer）を、別のノートで設計する。
- それ以外 → この形のSet-Tはno-goと記録する。原因がrenderer（S1 vs O0）か符号化（S2 vs S1）かを、分解から書く。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.set_training` が自動生成）

slot無しのScaffold-GS 15K：PSNR 30.138、SSIM 0.8997、LPIPS 0.2938、97,177 anchors、潰れたanchor 21.3%（異なるoffsetの数の平均 7.77/10）（公式：31.044、0.9110、0.2625、222,434）

（参考）公式のScaffold-GS 15K：PSNR 31.044、SSIM 0.9110、LPIPS 0.2625、222,434 anchors、潰れたanchor 0.0%（異なるoffsetの数の平均 5.97/10）

| λ | 系 | 完了seed | PSNR 平均 | SSIM 平均 | LPIPS 平均 | 全体 B 平均 | anchors | mask bits/anchor | mask % | offset % |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | O0 | 3/3 | 31.203 | 0.9134 | 0.2573 | 2,974,999 | 130,282 | 4.87 | 2.74 | 27.17 |
| 0.001 | S1 | 1/2 | 30.537 | 0.9039 | 0.2837 | 1,901,738 | 58,651 | 9.35 | 3.71 | 36.08 |
| 0.001 | S2 | 2/2 | 29.488 | 0.8940 | 0.3013 | 1,865,085 | 58,770 | 3.28 | 1.40 | 35.42 |
| 0.004 | O0 | 3/3 | 30.902 | 0.9075 | 0.2751 | 1,353,921 | 87,546 | 4.86 | 4.08 | 28.72 |
| 0.004 | S1 | 1/2 | 30.352 | 0.9018 | 0.2912 | 1,126,109 | 48,141 | 9.29 | 5.15 | 37.22 |
| 0.004 | S2 | 2/2 | 30.439 | 0.9014 | 0.2916 | 1,062,862 | 48,104 | 3.19 | 1.99 | 37.78 |
| 0.016 | O0 | 3/3 | 30.173 | 0.8960 | 0.3042 | 554,102 | 50,050 | 4.81 | 5.80 | 25.66 |
| 0.016 | S1 | 1/2 | 29.783 | 0.8930 | 0.3132 | 536,553 | 33,382 | 8.93 | 7.32 | 33.23 |
| 0.016 | S2 | 2/2 | 29.859 | 0.8931 | 0.3136 | 502,254 | 33,964 | 3.02 | 2.96 | 34.41 |

- 判定：S1・S2の12 runが揃ってから（事前規則）

<!-- results:end -->
