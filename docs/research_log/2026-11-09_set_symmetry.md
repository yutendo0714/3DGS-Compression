# 2026-11-09：Set-Tの途中診断（符号化側は効く、rendererで負ける）とE015の投入

## 要点

**E014（Set-T）の途中経過（9/12 run）**

E014の判定は、事前規則どおり12 runが揃ってから出す。H14はS2とO0だけで決まり、どちらも揃っている。同じレートでS2は公式より低いので、H14の不成立はほぼ確実。

- **符号化側（S2 vs S1、同じλ）は見積もりどおり効いた**。
  - maskのstream：約65%減（λ=0.016で37,250 B → 12,657 B・13,025 B）
  - offsetのstream：2〜5%減
  - この2つで全体の3.7%（λ=0.001）〜5.6%（λ=0.016）。E010の上限2.6〜6.1%と同じ大きさで、Setの「ラベルを送らない」分は、学習の中でほぼ取り切れている。
- **負けた原因はrenderer側**。
  - slot無しのScaffold-GS 15K：30.138 dB・97,177 anchors（公式31.044 dB・222,434）
  - コーデックの段でも、同じレートで公式より0.2〜0.5 dB低い。playroomの曲線は平らなので、この差は符号化側の5%を大きく上回る。
- **原因の候補：潰れたanchor**。
  - slot無しのScaffold-GS 15Kの21.3%のanchorで、10個のoffsetがすべて0.05以内に重なっていた（公式0.0%）。共有ヘッドでは、これは1個のGaussianと同じ。
  - Scaffold-GSはoffsetを0から始める（初期のanchorも、成長したanchorも）。公式はslotごとに出力が違うので問題にならないが、共有ヘッドでは10個が同じGaussianとして出発する。
  - α合成の順で勾配の大きさは違うが、Adamは大きさを正規化する。そのため、対称性が崩れないanchorが残る、と見ている。
- **外れ値が1本ある**（S2、seed 0、λ=0.001：28.32 dB。seed 1は30.66 dB）。
  - 25Kでは30.62 dBで、その後に下がった。訓練の損失は正常。
  - floatと復号後の値が一致するので、コーデックの不具合ではない。2つのテスト視点が約22 dBまで崩れていた。
  - slot無しの系は、テスト評価ごとに±0.3〜0.5 dB上下し、公式より不安定。
  - 規則どおり除外しない。

**E015を事前登録・投入**（[E015_set_uniform_init.md](../experiments/E015_set_uniform_init.md)）

- 変えるのは1つだけ：slot無しのScaffold-GSの段で、offsetの初期値をU[−1/2, 1/2]³（anchor自身のセルの中）にする。初期のanchorと、成長で加わるanchorの両方。
- 段階A：Scaffold-GS 15Kの1本で、関門G15a（テストPSNR ≥ 30.944 dB、公式−0.10 dB）。
- 段階B：関門を通れば、E014と同じ12 run。H15（S2u vs O0）は、S2uの6本が揃った時点で判定する。
- 関門の判定と段階Bの投入は、キューが自動で行う（`gsclab.analysis.set_init --gate`）。セッションが無くてもGPUは止まらない。

## 実装

- [`gsclab.models.scaffold_set`](../../src/gsclab/models/scaffold_set.py)：`set.offset_init=zeros|uniform`。既定のzerosは公式・E014と同じ。
- [`gsclab.jobs`](../../src/gsclab/jobs.py)：Scaffold-GSの段の変種`set_uniform`（出力は`outputs/scaffold15k_set_uniform`）。
- [`gsclab.analysis.set_training`](../../src/gsclab/analysis/set_training.py)：E015と共有する関数に分けた。E014の判定に関わる出力は、合成データでリファクタの前後が一字一句同じことを確認した（参考の1行が増えただけ）。潰れたanchorの割合（`collapse_stats`）を追加。
- [`gsclab.analysis.set_init`](../../src/gsclab/analysis/set_init.py)：E015の集計・G15a・H15。
- テスト：31件すべて通過。追加は次の3つ。
  - 初期化：uniformは範囲内で、slotどうしが異なる。zerosは公式と同じ。
  - `set.*`の指定がScaffoldの設定に渡る前に取り除かれること。
  - E015の関門と規則。

## スケジュール（訂正）

- E013は、3本でGPUを分け合っているため、見積もりより遅い（gardenが1本約6時間）。11/8の「約2.3日」から訂正する。
  - E015がE014の後の3本目の枠を使うので、E013は3本並行のまま進む時間が長くなる。
  - E015が関門G15aを通った場合（その枠を約1日使う）：3シーンのseed 0が揃うのは約1.3日後、全54 runは約2.9日後。
  - 関門を通らなかった場合（E015は約40分で終わる）：それぞれ約1日後、約2.6日後。
  - （02:39追記：最初は「約1日後・約2.7日後」と書いたが、E015の分を入れていなかったので直した。）
- E014は残り3本（S1、seed 1）で、約6時間。そのあとE015が自動で始まる。
- tmux `chain`は、e013a・e013b・e014・e015がすべて終わってから、Phase C（E001）を再開する（`scripts/train/after_sessions.sh`）。
