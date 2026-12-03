# E033：辞書の文脈（1）— DCAEの辞書とcross-attentionを、COSAの融合した文脈にそのまま入れる（新テーマの形1、開発用の3シーンでの予備実験）

- 作成：2026-11-22 08:00（目的・仮説・判定基準は結果を見る前に固定） / 状態：完了（9 runは2026-11-23 15:05に揃った。結論は下。2 seedの判定は[E043](E043_two_seeds.md)）
- 位置付け：
  - 新テーマ（[RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §7）の最初の形。DCAE（Lu et al., CVPR 2025）の辞書のブロックを、できるだけそのまま3DGSのコーデックに入れる。
  - DCAEでは、辞書は全画像で共有され、送らない。COSAはシーンごとに学習するので、この形では辞書もシーンごとに学習して、確率モデルと一緒に送る。辞書の大きさがそのままファイルの費用になる。DCAEと同じ128項目 × 64次元なら約39 KBで、COSAの確率モデル全体と同じ大きさになる。そこで小さくする（下）。
  - これが効かなくても、テーマは閉じない。送らない辞書（形2）、共通の特徴空間（形3）、近傍の集約を問い合わせに入れる形（形4）へ進む。この実験は、「辞書のcross-attentionが、シーンごとの学習の中で文脈を豊かにするか」を、最も素直な形で確かめる。
- 開発用のシーン（新テーマの開発に使う、事前に固定）：counter・kitchen・bonsai（mipnerf360の開発に使っていないシーンのうち小さい3つ）。残りの10シーンは最終の評価にとっておく。

## 方法

- モデル：[`gsclab.models.cosa_orbit_dict`](../../src/gsclab/models/cosa_orbit_dict.py)（Orbitの一般形を継承。回転とチャネル別ステップを入れるとO3）。
  - COSAの融合した文脈c（24 ch、座標の文脈＋復号したanchor latent。すべての属性の確率モデルが読む）に、DCAEのブロックの出力を足す：
    c' = c + FFN(softmax(c W_Q (D W_K)ᵀ / τ) D)
  - D：学習する辞書（N項目 × d次元）。V = D（DCAEと同じく射影なし）。τは学習。FFNの最後の層は0から始める（学習はO3から始まる）。
  - c'は、位置のスケール・offset・Gaussのスケール・特徴の確率モデルに渡る。anchor latentの確率モデル（cより前）はそのまま。
  - 復号器は、復号したlatentから同じc'を作る（復号器の変更）。辞書とブロックの重みは、COSAのネットワークと一緒にfp16で送る。
- 大きさ：N = 64、d = 16、FFNの幅32（重み約3,000個、fp16で約6 KB。COSAの確率モデルの約15%）。DCAE（128 × 640）より小さいのは、送る費用のため。結果を見る前に決めた。調整はしない。
- 系：

  | 系 | 中身 | run |
  |---|---|---|
  | O3 | Orbit-T | E023 |
  | OD | O3の設定＋`--variant orbit_dict`、`model.dict_entries=64 model.dict_dim=16 model.dict_hidden=32` | **新規** |

- シーン：counter・kitchen・bonsai。λ = 0.0006、0.002、0.008。seed 0。新規は9 run。公式のScaffold-GS 15Kから始める（E023と同じ）。
- 実装の確認（テスト）：
  - 辞書を切ると（N = 0）、Orbit-Tと1バイトも違わない。
  - 入れると、注意の重みの合計は1で、文脈が変わる。復号器は属性を半ステップ以内に戻す。台帳は全体を覆い、確率モデルのバイトは辞書のブロックの重みの数のちょうど2倍だけ増える。
- 試運転（キューの最初、counter、解像度1/4、λ = 0.002、1,500 iter、maskの確定を1,000 iterに早める）：学習 → 圧縮 → 復号 → 評価が通り、台帳と`decode_check`が通ることを確かめてから、9 runに進む。通らなければ、原因を直してから進む（この記録に書く）。

## 評価と判定基準（事前固定）

- E023と同じ：実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS。3シーンの平均曲線どうしのBD-rate（PCHIP、共通区間）。
- **H33（予備実験の基準）**：OD vs O3の3シーンの平均曲線で、PSNRのBD-rateが−1%以下、かつSSIM・LPIPSのBD-rateが0以下。
  - 予備実験なので、最終の評価（−2%、10シーン）より弱い基準にする。見たいのは「育てる価値のある信号があるか」。
- 9 runが揃った時点で判定する。外れ値は除外しない。

判定：

- 成立 → 「辞書のcross-attentionは、シーンごとの学習でも文脈を豊かにする」と記録する。辞書の大きさと送る費用の釣り合い、送らない辞書（形2）を、別のノートで設計する。
- 不成立 → 記述の数字で、どこで失ったかを分けて記録する（辞書の送る費用、各streamのバイト、注意の重みの偏り）。形2（送らない辞書）は、送る費用がない分、形1が負けた理由の一部を除けるので、どちらの場合も次に設計する。

記述（判定に使わない）：

- シーンごとのBD-rate、同じλでのサイズとPSNRの差、streamごとのバイトの差（辞書のブロックの費用を含む）。
- 注意の重みの使われ方：各項目の平均の重みと、上位の項目に集まる割合（HiDEの指摘する偏り）。
- 全runの`decode_check`。

## 実行

- tmux `e033`、[`scripts/train/queue_E033.sh`](../../scripts/train/queue_E033.sh)：試運転 → 9 run（counter、kitchen、bonsaiの順、各シーンでλ = 0.002、0.008、0.0006）。
- E032のプールの横で、1本ずつ回す（E030・E031と同じ仕組み）。プールの予約とGPUの使用量の両方に必要な量を足して21.5 GB以内のときだけ始め、`logs/gpu_reservations/e033.json`に予約し、プロセスのGPUメモリに上限をかける（試運転は5 GB、各runはE023の見積もり＋1 GB）。

## 経過（記述。判定は9 runが揃ってから）

- 試運転（2026-11-22 10:19〜10:28）：学習 → 圧縮 → 復号 → 評価が通り、台帳（6,888,540 B）と`decode_check`（全streamで半ステップ以内、maskは一致）が通った。
- counter λ0.002（13:17）：O3比でサイズ−0.70%、PSNR +0.055 dB。streamは、特徴−39.0 KB・Gaussのスケール−11.8 KB・latent +23.4 KB・確率モデル+6.0 KB（辞書の重み）。辞書の使われ方（[`gsclab.probes.dict_usage`](../../src/gsclab/probes/dict_usage.py)）：64項目のうち実質4.8項目、最上位の1項目が重みの63%、辞書の項の大きさは文脈のRMSの26%。
- counter λ0.008（15:55）：O3比でサイズ+0.22%、PSNR **+0.537 dB**。ただし、O3のこの点そのものが、公式のfloat（O0：28.254 dB・1.149 MB）より0.49 dB低い（サイズは5%小さい）。latentの4チャネルの使われ方が違う：O3は4チャネルとも使い（24.8・27.6・17.7・10.4 KB）、ODは2チャネルが潰れて（25.6・0.04・13.6・0.06 KB）、特徴が36 KB増えた。辞書は実質8.4項目、項の大きさは文脈のRMSの45%。
  - 解釈の候補（確かめていない）：辞書が、latentのチャネルの潰れ方（COSAの学習で起きる、[E016](E016_reco_training.md)の結論を参照）を変えた。あるいは、O3のこの点がseedによって悪い側に出た。seedだけを変えたO3（[E039](E039_o3_seed_reference.md)）で、どちらかを見分ける。
- counter λ0.0006（18:40）：O3比でサイズ+0.11%、PSNR +0.030 dB。streamは、特徴−6.5 KB・Gaussのスケール−5.4 KB・latent +9.5 KB・確率モデル+6.0 KB。latentは、O3もODも3つ目のチャネルが潰れている（O3：61.5・39.5・0.04・50.7 KB、OD：60.9・59.0・0.04・41.3 KB）。辞書は実質2.4項目（上位4項目で重みの99%）で、項の大きさは文脈のRMSの48%。`decode_check`は通った。
  - counterの3点を通すと、辞書のrunは、どのλでもlatentのチャネルの使い方を変え、使う項目は2〜8個に偏っている。λが小さいほど偏る（4.8・8.4・2.4項目、λ0.002・0.008・0.0006）。
- kitchen λ0.002（22:07）：O3比でサイズ+0.25%、PSNR −0.013 dB。streamは、特徴+1.7 KB・offset +2.0 KB・latent −3.3 KB・確率モデル+6.0 KB。
  - latentの潰れ方は、O3とODで同じだった（2つ目と3つ目のチャネルが潰れる。O3：73.6・0.04・0.04・54.5 KB、OD：72.6・0.04・0.04・52.2 KB）。
  - 辞書は実質6.2項目（最上位の1項目が重みの41%、上位16項目で100%）。項の大きさは文脈のRMSの32%。
  - `decode_check`は通った。
  - counterと違い、latentの使い方を変えず、得もなかった（辞書の重みの6 KBの分だけ大きい）。
- kitchen λ0.008（01:18）：O3比でサイズ−0.62%、PSNR +0.088 dB。streamは、特徴−13.6 KB・offset −2.1 KB・Gaussのスケール+2.2 KB・latent +0.8 KB・確率モデル+6.0 KB。
  - latentの潰れ方は、O3とほぼ同じ（O3：35.9・0.04・0.04・0.04 KB、OD：36.5・0.3・0.04・0.04 KB。どちらも1チャネルだけを使う）。
  - 辞書は実質7.3項目（最上位の1項目が重みの65%、上位16項目で84%）。項の大きさは文脈のRMSの38%。
  - `decode_check`は通った。
- kitchen λ0.0006（04:53）：O3比でサイズ+0.67%、PSNR −0.110 dB。streamは、特徴+48.5 KB・offset +6.8 KB・latent −24.9 KB・確率モデル+6.0 KB。
  - latentの潰れ方が変わった：O3は3チャネルを使い（74.7・0.04・50.0・49.5 KB）、ODは2チャネルだけ（85.3・0.04・0.04・64.0 KB）。潰れたチャネルの分、特徴のビットが増えた。
  - 辞書は実質6.3項目（最上位の1項目が重みの55%、上位16項目で98%）。項の大きさは文脈のRMSの52%。
  - `decode_check`は通った。
  - ここまでの6点のうち4点（counterの3点とこの点）で、辞書のrunはlatentのチャネルの使い方を変えた。辞書の項は文脈cの関数なので、新しい情報は足さない。latentのチャネルが潰れると、文脈の情報が減り、特徴のビットが増える向きに働く（解釈の候補、確かめていない）。
- bonsai λ0.002（08:22）：O3比でサイズ+0.69%、PSNR −0.023 dB。streamは、特徴+47.4 KB・offset −2.5 KB・Gaussのスケール+3.3 KB・latent −36.1 KB・確率モデル+6.0 KB。
  - latentの潰れ方が変わった：O3は2チャネルを使い（60.0・0.04・0.04・43.7 KB）、ODは1チャネルだけ（67.5・0.05・0.05・0.05 KB）。kitchen λ0.0006と同じ形で、潰れたチャネルの分（−36 KB）より、特徴のビットが多く増えた（+47 KB）。
  - 辞書は実質2.1項目（最上位の1項目が重みの74%、上位4項目で100%）。項の大きさは文脈のRMSの43%。
  - `decode_check`は通った。
  - 7点のうち5点で、辞書のrunはlatentのチャネルの使い方を変えた。そのうち、潰れるチャネルが増えた3点（counter λ0.008、kitchen λ0.0006、この点）は、どれも特徴のビットが35〜48 KB増えた。
- 08:47、結果の表に、latentのチャネルごとのバイトと辞書の使われ方の表を足した（記述、判定に使わない。[`dict_context`](../../src/gsclab/analysis/dict_context.py)が自動で作る）。7点を並べると、特徴のstreamの差は、使われるlatentのチャネルの数の差とそろって動く。
  - 1つ減った・2つ減った3点：特徴+35.7〜+48.5 KB。
  - 1つ増えた1点（counter λ0.002）：特徴−39.0 KB。
  - 同じ数の3点：特徴−13.6〜+1.7 KB。
  - 辞書の効きは、latentのチャネルの潰れ方の違い（runごとに変わりうる）と重なって見えている（解釈の候補、確かめていない）。同じ形の差が、seedだけを変えたO3（[E039](E039_o3_seed_reference.md)）にも出るかを、E039のrunで見る。
- bonsai λ0.008（11:42）：O3比でサイズ+0.90%（+8.6 KB）、PSNR +0.077 dB。
  - streamは、特徴−3.7 KB・offset −0.7 KB・Gaussのスケール+2.0 KB・latent +2.5 KB・位置スケール+1.2 KB・anchorの位置+1.1 KB・確率モデル+6.0 KB（辞書の重み）。anchorはODが640個多い（74,541個と73,901個、+0.9%）。
  - latentは、O3もODも4チャネルとも使う（O3：29.4・22.9・12.3・16.5 KB、OD：31.9・26.8・13.4・11.4 KB）。潰れ方が同じで、特徴の差は小さい。
  - 辞書は実質14.9項目（最上位の1項目が重みの44%、上位16項目で78%）。ここまでの8点で最も多くの項目を使う。項の大きさは文脈のRMSの56%。
  - `decode_check`は通った。
  - 8点のうち、潰れるチャネルの数がO3とODで同じ4点（counter λ0.0006、kitchen λ0.002・λ0.008、この点）では、特徴の差は−13.6〜+1.7 KB、サイズの差は−0.62〜+0.90%（平均+0.16%）、PSNRの差は−0.013〜+0.088 dB（平均+0.046 dB）。辞書の重みの6 KBは、λ0.008の点では全体の0.6%にあたる（記述、判定に使わない）。
- 11:45、結果の表にW&Bのリンクの列（O3 · OD）を足した（[`dict_context`](../../src/gsclab/analysis/dict_context.py)が自動で作る）。
- bonsai λ0.0006（15:05、9本目）：O3比でサイズ+0.07%（+3.5 KB）、PSNR −0.050 dB。
  - streamは、特徴−48.4 KB・latent +50.0 KB・offset −3.6 KB・位置スケール−2.7 KB・Gaussのスケール+2.5 KB・anchorの位置−0.4 KB・確率モデル+6.0 KB（辞書の重み）。anchorはODが248個少ない（234,707個と234,955個、−0.1%）。
  - latentの潰れ方が変わった：O3は2チャネルを使い（92.6・0.04・0.04・71.5 KB）、ODは3チャネル（87.2・65.6・0.04・61.2 KB）。counter λ0.002と同じ形で、使うチャネルが1つ増えた分（latent +50.0 KB）、特徴のビットが減った（−48.4 KB）。
  - 辞書は実質2.8項目（最上位の1項目が重みの64%、上位4項目で100%）。項の大きさは文脈のRMSの46%。
  - `decode_check`は通った。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.dict_context` が自動生成。開発用の3シーン、seed 0。OD 9/9 run）

| シーン | λ | O3：PSNR / SSIM / LPIPS / MB | OD：PSNR / SSIM / LPIPS / MB | サイズ OD/O3 − 1 | ΔPSNR dB | streamの差（特徴 / offset / Gaussのスケール / latent / 確率モデル、KB） | W&B（O3 · OD） |
|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 29.834 / 0.9154 / 0.1921 / 5.580 | 29.864 / 0.9159 / 0.1916 / 5.586 | +0.11% | +0.031 | -6.5 / -0.1 / -5.4 / +9.5 / +6.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5kk9r8fj) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6n2uj5it) |
| counter | 0.002 | 29.412 / 0.9020 / 0.2186 / 3.110 | 29.468 / 0.9030 / 0.2168 / 3.089 | -0.70% | +0.055 | -39.0 / -0.7 / -11.8 / +23.4 / +6.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/o57xvr06) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/54pffm4y) |
| counter | 0.008 | 27.766 / 0.8505 / 0.2946 / 1.092 | 28.304 / 0.8622 / 0.2828 / 1.094 | +0.22% | +0.537 | +35.7 / +3.0 / +1.2 / -41.2 / +6.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ip1pamse) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ldzpha8m) |
| kitchen | 0.0006 | 31.788 / 0.9283 / 0.1275 / 5.985 | 31.678 / 0.9268 / 0.1293 / 6.025 | +0.67% | -0.110 | +48.5 / +6.8 / +0.2 / -24.9 / +6.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ozq9zxgo) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/z596opve) |
| kitchen | 0.002 | 31.180 / 0.9178 / 0.1483 / 2.955 | 31.167 / 0.9179 / 0.1483 / 2.962 | +0.25% | -0.013 | +1.7 / +2.0 / +0.0 / -3.3 / +6.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fekopod8) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6f3i5rti) |
| kitchen | 0.008 | 29.370 / 0.8797 / 0.2207 / 0.978 | 29.458 / 0.8811 / 0.2189 / 0.972 | -0.62% | +0.088 | -13.6 / -2.1 / +2.2 / +0.8 / +6.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/n55rsq8x) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7l1cc61y) |
| bonsai | 0.0006 | 33.015 / 0.9468 / 0.1870 / 4.875 | 32.966 / 0.9468 / 0.1867 / 4.878 | +0.07% | -0.050 | -48.4 / -3.6 / +2.5 / +50.0 / +6.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rada4c2u) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qou6chav) |
| bonsai | 0.002 | 32.349 / 0.9369 / 0.2059 / 2.509 | 32.326 / 0.9366 / 0.2061 / 2.526 | +0.69% | -0.023 | +47.4 / -2.5 / +3.3 / -36.1 / +6.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0b8578uc) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/vwd526um) |
| bonsai | 0.008 | 30.413 / 0.9014 / 0.2634 / 0.950 | 30.490 / 0.9018 / 0.2625 / 0.959 | +0.90% | +0.077 | -3.7 / -0.7 / +2.0 / +2.5 / +6.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/de69qkl4) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/k11rp0rx) |

latentのチャネルと辞書の使われ方（記述。潰れたチャネル：1 KB未満）：

| シーン | λ | O3のlatent（KB、ch 0〜3） | ODのlatent | 潰れたch O3 → OD | 特徴の差（KB） | 辞書：実質の項目 / 最上位の割合 / 文脈のRMS比 |
|---|---|---|---|---|---|---|
| counter | 0.0006 | 61.5 · 39.5 · 0.04 · 50.7 | 60.9 · 59.0 · 0.04 · 41.3 | 1 → 1 | -6.5 | 2.4 / 0.74 / 0.48 |
| counter | 0.002 | 46.7 · 0.04 · 0.04 · 44.3 | 45.3 · 0.04 · 34.1 · 35.0 | 2 → 1 | -39.0 | 4.8 / 0.63 / 0.26 |
| counter | 0.008 | 24.8 · 27.6 · 17.7 · 10.4 | 25.6 · 0.04 · 13.6 · 0.06 | 0 → 2 | +35.7 | 8.4 / 0.59 / 0.45 |
| kitchen | 0.0006 | 74.7 · 0.04 · 50.0 · 49.5 | 85.3 · 0.04 · 0.04 · 64.0 | 1 → 2 | +48.5 | 6.3 / 0.55 / 0.52 |
| kitchen | 0.002 | 73.6 · 0.04 · 0.04 · 54.5 | 72.6 · 0.04 · 0.04 · 52.2 | 2 → 2 | +1.7 | 6.2 / 0.41 / 0.32 |
| kitchen | 0.008 | 35.9 · 0.04 · 0.04 · 0.04 | 36.5 · 0.30 · 0.04 · 0.04 | 3 → 3 | -13.6 | 7.3 / 0.65 / 0.38 |
| bonsai | 0.0006 | 92.6 · 0.04 · 0.04 · 71.5 | 87.2 · 65.6 · 0.04 · 61.2 | 2 → 1 | -48.4 | 2.8 / 0.64 / 0.46 |
| bonsai | 0.002 | 60.0 · 0.04 · 0.04 · 43.7 | 67.5 · 0.05 · 0.05 · 0.05 | 2 → 3 | +47.4 | 2.1 / 0.74 / 0.43 |
| bonsai | 0.008 | 29.4 · 22.9 · 12.3 · 16.5 | 31.9 · 26.8 · 13.4 · 11.4 | 0 → 0 | -3.7 | 14.9 / 0.44 / 0.56 |

| 比較（3シーンの平均曲線） | PSNR | SSIM | LPIPS |
|---|---|---|---|
| OD vs O3 | -3.30% | -3.11% | -2.35% |

- H33（OD vs O3：PSNR BD ≤ -1%、SSIM・LPIPS ≤ 0）：**成立**

シーンごとのBD-rate（記述）：

| シーン | PSNR | SSIM | LPIPS |
|---|---|---|---|
| counter | -11.24% | -7.45% | -6.39% |
| kitchen | -1.75% | -1.09% | -1.10% |
| bonsai | +1.26% | +1.25% | +1.21% |

<!-- results:end -->

## 結論（2026-11-23 15:11）

- 2 seedの判定（[E043](E043_two_seeds.md)、12-03 12:18）：H33は**成立**（2 seedの平均曲線で、PSNR −2.29%、SSIM −1.93%、LPIPS −1.51%）。ただし、強さはseedの揺れの中にある。18点の対応のある比べは+0.019 ± 0.035 dBで、O3の崩れた1点を除くと−0.011 ± 0.018 dBである。詳しくはE043。

**判定：H33成立（seed 0、事前の規則どおり）。** OD vs O3の3シーンの平均曲線で、PSNRのBD-rateは−3.30%（基準 ≤ −1%）、SSIMは−3.11%、LPIPSは−2.35%（基準 ≤ 0）。

- 事前の分岐のとおり、「辞書のcross-attentionは、シーンごとの学習でも文脈を豊かにする」と記録する。
- 分岐の「次」（辞書の送る費用との釣り合い、送らない辞書＝形2）は、すでに別のノートで設計して回している：[E037](E037_feature_slices.md)（DCAEの確率モデルの形、辞書あり・なし）、[E041](E041_shared_prior.md)（シーンをまたいで学ぶ確率モデルと辞書、送らない）、[E045](E045_shared_prior_no_dict.md)（E041の辞書なし）。
- 最終の評価に進めるかは、[E043](E043_two_seeds.md)の2 seedの判定で決める。E043の規則では、seed 0と2 seedの判定が食い違ったら、両方を記録して2 seedに従う。ODのseed 1の9 runは、15:09にE043のpart Cで始まった（GPUの順番待ち）。O3のseed 1は[E039](E039_o3_seed_reference.md)。

**分かったこと（記述、判定に使わない）**

1. 得は、counterの1点に大きく寄っている。
   - シーンごとのBD-rateは、counter −11.24%、kitchen −1.75%、bonsai +1.26%。
   - counterの差の大部分は、λ0.008の1点から来る。ODはサイズ+0.22%で、PSNRが+0.537 dB。ほかの2点は、+0.11%・+0.031 dBと、−0.70%・+0.055 dB。
   - この点は、[E023](E023_orbit_heldout.md)でO3が公式から外れた唯一の点だった。公式は28.254 dB・1.149 MB、O3は27.766 dB・1.092 MB（−0.487 dB）。ODは28.304 dB・1.094 MBで、O3と同じサイズのまま、公式のPSNRに戻った。
   - O3がこの点で低いのは、O3の形のせいか、seedのせいか。E039（O3のseed 1）で分かる。ODの得が、O3の低さを取り戻しただけなのか。E043の2 seedで読む。
2. 特徴のstreamの差は、latentのチャネルの潰れ方の差とそろって動く（9点）。
   - ODで潰れるチャネルが増えた3点（counter λ0.008、kitchen λ0.0006、bonsai λ0.002）：特徴+35.7〜+48.5 KB。
   - 減った2点（counter λ0.002、bonsai λ0.0006）：特徴−39.0・−48.4 KB。
   - 同じ4点（counter λ0.0006、kitchen λ0.002・λ0.008、bonsai λ0.008）：特徴−13.6〜+1.7 KB。サイズの差は−0.62〜+0.90%（平均+0.16%）、PSNRの差は−0.013〜+0.088 dB（平均+0.046 dB）。
   - 辞書の項は文脈cの関数なので、新しい情報は足さない。点ごとのサイズの差の大部分は、潰れ方の違い（runごとに変わりうる）から来る、と読める（解釈の候補、確かめていない）。
   - 何も変えないO3でも同じ大きさの潰れ方の違いが出るかは、E039のseed 1で見る。
   - counter λ0.008のPSNRの得（+0.537 dB）は、この形では説明できない。この点では、ODのほうが潰れるチャネルが多く（O3 0 → OD 2）、それでもサイズはほぼ同じだった。
3. 辞書の使われ方は偏る。
   - 実質の項目数は64項目のうち2.1〜14.9（中央値6.2）。最上位の1項目が重みの41〜74%を持つ。
   - 項の大きさは、文脈のRMSの26〜56%で、小さくはない。
4. 辞書の重みの費用は、確率モデルの+6.0 KB（全点で同じ）。λ0.008の点では全体の約0.6%、λ0.0006の点では約0.1%にあたる。
