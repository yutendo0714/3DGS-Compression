# E017：Set-T — 公式のScaffold-GS 15Kから出発し、コーデックの段でrendererを差し替える

- 作成：2026-11-09 11:38（目的・仮説・判定基準は結果を見る前に固定） / 状態：事前登録（E018の後に自動で開始。2026-11-10 01:23に、GPUメモリのため一度止めた）
- W&B：group `E017`
- 位置付け：Setの学習版の3つ目の形。E014・E015で、Setの符号化側は見積もりどおりに効いた（同じλで全体の3.5〜5.4%）。足りないのは、slot無しのrendererの画質だった。
  - E015で、潰れたanchorを0%にしても画質は戻らず、潰れは原因ではないと分かった（[E015](E015_set_uniform_init.md)の結論）。
  - 残る大きな差はanchorの数。slot無しのrendererでScaffold-GSの段を学習すると、anchorの成長が公式の半分にとどまる（97K・107K vs 222K）。
  - この形では、anchorの集合を公式と同じにする。公式のScaffold-GS 15Kから出発し、rendererだけをコーデックの段で差し替える。

## 方法

新しいコードはない。[`gsclab.models.cosa_set`](../../src/gsclab/models/cosa_set.py)の既存の経路を使う。

- 出発点：公式のScaffold-GS 15K（`outputs/scaffold15k`、O0と同じ1本、222,434 anchors）。
- 共有ヘッドの初期値：
  - 読み込み時に、公式のslot MLPから共有ヘッドへ蒸留する（`set_distill_steps=2000`、E014で実装済み、全slot・ランダムな視線方向の出力を回帰）。
  - E014の最初の試みでは、蒸留直後の訓練PSNRが19.96 dB（公式33.99 dB）だった。それを見て、この形は採らなかった。今回は30Kのコーデックの段で回復するかを見る。
- コーデックの段：公式float（30K）のまま。特徴・offset・スケール・共有ヘッドは学習し、anchorの位置は固定（公式と同じ）。
- 学習の予算はO0と同じ（Scaffold-GS 15K＋コーデック30K）。蒸留は描画を伴わない2000 stepのMLPの回帰で、学習の予算には数えない。

### 系

| 記号 | Scaffold-GS 15K | コーデック30K |
|---|---|---|
| O0 | 公式 | 公式float。[E012](E012_orbit_training_replicates.md)の3 seed |
| S1o | 公式 | `model.set_renderer=true`（rendererの差し替えだけ） |
| S2o | 公式 | `model.set_renderer=true model.set_canonical_order=true`（Set-Tの本体） |

- シーン：deep_blending/playroom。λ = 0.001、0.004、0.016。seed 0と1。

### 段階A（関門、1 run）

- S2o、λ=0.004、seed 0。
- **G17a（関門）**：テストPSNR ≥ **30.802 dB**（O0の3 seed平均30.902 dB − 0.10 dB。E015のG15aと同じ許容幅）。
- 不成立なら、段階Bは回さない。この形のSet-Tは、rendererの画質で止まると記録する。

### 段階B（G17a成立のときだけ）

- S2oの残り5 run（seed 0のλ=0.016・0.001、seed 1の3 run）→ S1oの6 run。
- 段階Aのrunは、S2oのseed 0・λ=0.004として使う。

## 評価と判定基準（事前固定）

- 評価はE012・E014と同じ：
  - 実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS
  - seedの平均で作った3点曲線どうしのBD-rate（PCHIP）
  - seedのブートストラップ（2000回、乱数seed 0）の5〜95パーセンタイル
- **H17（Set-Tは公式COSAより良い）**：S2o vs O0について、H14と同じ3条件をすべて満たす。
  - PSNRのBD-rateが−5%以下
  - そのブートストラップの95パーセンタイルが0未満
  - SSIMとLPIPSのBD-rateがともに0以下
- H17はS2oとO0だけで決まるので、S2oの6 runが揃った時点で判定する。
- 外れ値は除外しない。全runで`gsclab.analysis.decode_check`を確認する（記述）。
- 分解（記述、判定に使わない。12 runが揃ってから）：
  - S1o vs O0（renderer）
  - S2o vs S1o（詰め直し）
  - S1o vs S1、S2o vs S2（E014との比較：Scaffold-GSの段を公式にした効果）

判定：

- H17成立 → この形のSet-TをG3（3シーン×3レート）へ進める。
- H17不成立だが、S2o vs O0の3指標のBD-rateがすべて0以下 → 「小さい改善」と記録する。Orbit-Tとの組み合わせを、別のノートで設計する。
- それ以外 → この形のSet-Tはno-goと記録する。分解から原因を書く。

## 実行メモ

- 2026-11-10 01:16：E016が終わり、段階Aが自動で始まった。
- 01:23：段階Aを止めた。
  - 理由：GPUメモリが24.5 GB中23.8 GBに達し、3本とも3.6〜5.2 s/itに落ちた（E013の2本は、それまで3.35 it/s・1.85 it/s）。
  - E017は、公式の222,434 anchorsから、slot無しのヘッドで始まる。ヘッドはGaussianごと（anchorあたり10行）に評価するので、その活性がE014（97,177 anchors）の2倍以上になる。増えたメモリは約6 GB。
  - 止めたrunの途中の出力は`outputs/E017/deep_blending/playroom/set_lmb0.004_canonical_seed0_aborted_20261110T0123`に残した。性能の判断には使わない。
- 対処（計算の値は変えない）：
  - 学習のときだけ、共有ヘッドの活性を保存せず、逆伝播で計算し直す（`torch.utils.checkpoint`。`model.set_activation_checkpoint`、既定で有効）。
  - 出力と勾配が変わらないことをテストした。
  - 判定基準と方法（初期化、蒸留、学習の予算、評価）は変えていない。
- 段階Aは、E018の後に3本目の枠で回す（`scripts/train/queue_E017.sh`）。始まったら、メモリと速度を確認する。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.set_swap` が自動生成）

- G17a：段階A（S2o、λ=0.004、seed 0）の結果待ち

<!-- results:end -->
