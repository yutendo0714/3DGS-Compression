# E007：Set-R — 同じanchor内のoffset集合の相関（学習なし）

- 作成：2026-11-03 01:25（目的・仮説・判定基準は結果を見る前に固定） / 状態：実行待ち（tmux `e007`、E006の後）
- W&B：group `E007`（job_type `analysis`）
- 位置付け：[研究計画 §4b（Phase 1R）](../RESEARCH_PLAN.md)。G1（[E002](E002_pilot0_headroom.md)）の判定は変えない。

## 発端

提案資料のDECISION_GATESでは、SetCOSAのG1は「K分布に偏りがある」ことと「Direct以外のgeometry codingが実際に効く」ことの2つである。E002で測ったのはslotラベルと順序の情報（上限は全体の1.5〜3.7%で、3案のうち最大）だけで、後者は測っていない。COSAは各active slotのoffset（3座標）を、文脈（幾何文脈・latent・位置スケール）だけから独立に符号化しており、同じanchorの他のoffsetを条件にしない。offset streamは全体の20〜30%を占める。Gaussian集合としての幾何（例：同じanchorのGaussianが局所的な面の上に並ぶ）が残っていれば、集合として符号化する余地がある。

## 方法（学習なし）

- 対象：[E005](E005_encode_time_steps.md)と同じ4 run。
- 各anchorのactive slotをslot番号の昇順に並べ、各offsetの標準化残差（symbol/σ、3座標）を、同じanchorで**先に復号したoffset**から予測する。入力は、先行slotのoffset値・標準化残差・mask（先行slot分のみ、他は0）、自分のslot番号、位置スケールとする（すべて復号器が持つ値）。
- 予測器：線形（ridge）と小MLP（64ユニット）。anchorの半分で学習し、残り半分で評価して全anchorへ換算する。予測器の重みはFP16で課金する（E002の異属性文脈と同じ`conditional_bits`）。
- 出力：offset streamのビット削減率、正味の削減（全体比）、先行slotを持つactive slotの割合。

## 仮説と判定基準（事前固定）

- **H7**：線形・MLPの良い方の正味の削減が、4 run中3 run以上で全体の1%以上。
- 判定：
  - H7成立 → 集合としてのoffset符号化（anchor内の自己回帰、またはSetCOSAの幾何符号化モード）をPhase 1Rの候補に残す。Setのラベル・順序の上限と合わせて5%に届くかを検討する。
  - H7不成立 → Setの幾何符号化側の余地も小さいと記録する。
- 1%は、研究計画 §4bの「対象streamが重ならない再定式化を組み合わせるときの各成分の下限」。

## 結果

<!-- results:start -->
<!-- results:end -->
