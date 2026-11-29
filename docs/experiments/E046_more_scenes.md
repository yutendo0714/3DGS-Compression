# E046：共有の確率モデルと辞書を学ぶシーンを、6から24に増やす（PD24・P24、2 seed）

- 作成：2026-11-23 19:06（E041の共有の部品を学ぶ段の結果と、E041の開発用の1本目を見てから。目的・仮説・判定基準は、この実験の結果を見る前に固定） / 状態：事前登録
- 位置付け：
  - 新テーマの軸（DCAEのように、外部の辞書を符号器と復号器に持たせ、コンテクストモデルを豊かにする）。DCAEの辞書は、数十万枚の画像で学ぶ。[E041](E041_shared_prior.md)（PD6）・[E045](E045_shared_prior_no_dict.md)（P6）・[E047](E047_geo_context.md)（GM6・GD6）は、DL3DVの6シーンで学ぶ。
  - 典型的な構造の辞書が効くには、学ぶデータが多いことが要るかもしれない。2026-11-23 04:38の方針（[RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §6）で、6シーンの結果だけで外部の辞書の仮説を判断しないと決め、学ぶシーンを増やす実験を別に事前登録するとした。この実験は、E041の形のまま、学ぶシーンだけを4倍にする。
  - 辞書なし（P24）も同じく学ぶ。データを増やしたときに、辞書そのものの効き目（PD24 vs P24）が大きくなるかを、6シーンのとき（E045のPD6 vs P6）と並べて読む。
  - E041の学ぶ段（16:16に終わった）：辞書は潰れなかった（各シーンの実質の項目は、128項目のうち14.0〜72.4）。一部の項目は、シーンをまたいで共通に使われた（6シーンすべてが使う項目11）。latentは、6シーンとも ch 2・3が潰れた。
  - E041の開発用の1本目（counter λ0.002、18:34に終わった。判定は9 runが揃ってから）：
    - O3より+0.053 dB、サイズは+1.14%。
    - 辞書は実質8.9項目を使った。学ぶ段の6シーンの半分以上が使う項目に、重みの0.98が載った。
  - 各シーンを全λで学ぶ形は、この実験に入れない。この実験の学ぶ段の結果を見てから、別に事前登録する（§7の候補に足す）。
- 開発用のシーン：counter・kitchen・bonsai（§7）。

## 方法

### 学ぶシーン（[`gsclab.dl3dv`](../../src/gsclab/dl3dv.py)）

- 24シーン：E041の6シーン（E041のλのまま）＋ 新しい18シーン。
- 新しいシーンの選び方：
  - DL3DVの223シーンのうち、E035の8シーンを除く215シーンを名前の順に並べる。それを`numpy.random.default_rng(20261123).permutation`の順に取る。
  - 各シーンで、公式のScaffold-GS 15Kを回す（E041と同じ設定。画像はCPU、voxelの大きさはシーンから決める）。
  - 次の2つの場合は、そのシーンを飛ばして、次の順のシーンを取る。18シーンが揃うまで続ける。
    - Scaffold-GS 15Kが、2回とも結果を残さずに止まる（6.0 GB、次に9.0 GB）。
    - anchorが40万個を超える。E041が、E035の残りの2シーン（46万〜56万）を外したのと同じ理由（メモリ）。
  - 選んだシーンと飛ばしたシーンは、`outputs/E046/scenes.json`に残す。
  - 候補の先頭（参考）：4309efd5・a06d96bf・a54a2808・1fef1907・c3419fd9・a693bcc2・…。先頭の30シーンの画像は、77〜420枚。
- λ：新しい18シーンには、選んだ順に0.0006・0.002・0.008を繰り返す（λごとに6シーン）。E041の分と合わせると、λごとに8シーン。

### 共有の部品を学ぶ（[`gsclab.models.cosa_prior_pretrain`](../../src/gsclab/models/cosa_prior_pretrain.py)）

- E041と同じ手順で学ぶ。30,000回、seed 0、シーンは1回ずつ順に回る。共有の部品は、計720,000回の更新を受ける。
  - PD24：`model.orbit_linear=true model.dict_entries=128 model.dict_dim=32 model.dict_hidden=64`（E041のPD6と同じ）。
  - P24：`model.orbit_linear=true model.dict_entries=0`（E045のP6と同じ）。
- 学ぶ段は、PD24・P24それぞれseed 0の1回。2つの学ぶ段は、同時には回さない（RAMのため）。
- メモリの見込み（下調べ、2026-11-23 18:50〜19:00。判定に使わない）：
  - RAM：E041の3シーンを、学ぶ段と同じ形で読み込んで測った。
    - 変える前は、3シーンで6.8 GBだった。このうち約4 GBは、解放済みのヒープ（float32の画像の写し）だった。
    - 学ぶ段のコードを、数値を変えずに2点変えた。
      - 評価の視点もuint8で持つ。評価のときだけ、CPUでCOSAのfloat32に戻す。COSAの読み込みと1ビットも違わないことを、256通りの値で確かめた（テスト）。
      - シーンを読み込んだ後に、解放済みのヒープをOSに返す。
    - 変えた後は、3シーンで2.7 GBになった（各シーンはほぼ画像の分で、0.5〜0.65 GB）。24シーン（約7,900枚）では、約15 GiBの見込み。
    - 学ぶ段の記録（`metrics.jsonl`）に、最大のRAMを足した。
    - E047の学ぶ段も、この変えたコードで回る（同じ繰り返しを使う）。
  - 学習の視点は、これまでどおり、各回にGPUでfloat32に戻す。
    - PyTorchは、GPUでスカラーで割るときに、逆数を掛ける。そのため、256通りのうち126通りの値で、COSAのfloat32と1 ulp違う（下調べで見つけた）。
    - E041・E045の学ぶ段も同じだったので、そのままにした。どの学ぶ段も同じように学ぶようにするため。
  - GPU：
    - シーンの状態は、1 anchorあたり約1.35 KB（パラメタ・勾配・Adamの2つの状態。E041のcheckpointから計算）。24シーン（約430万anchor）で約5.8 GB。
    - 1シーンの1回の一時的なメモリは、E041で約3.5 GiB（最大4.91 GiBから、シーンの状態を引いた分）。
    - 合わせて約10 GiBの見込み。
  - 時間：1回の学ぶ段は約42時間の見込み（E041の6シーンで10.6時間）。

### 系と比べ方

| 系 | 中身 | run |
|---|---|---|
| O3 | Orbit-T（シーンごとの確率モデルを送る） | E023（seed 0）、[E039](E039_o3_seed_reference.md)（seed 1） |
| PD（PD6） | 共有の確率モデル＋辞書（DL3DVの6シーンで学ぶ） | E041（seed 0）、[E043](E043_two_seeds.md)（seed 1） |
| P（P6） | 共有の確率モデル（6シーン、辞書なし） | E045（2 seed） |
| **PD24** | 共有の確率モデル＋辞書（24シーンで学ぶ、固定、送らない） | 新規：学ぶ段1回 ＋ 18 run |
| **P24** | 共有の確率モデル（24シーン、辞書なし、固定、送らない） | 新規：学ぶ段1回 ＋ 18 run |

- 開発用のrunは、E041と同じ形（`--variant shared_prior`、Orbit-L、`model.shared_prior=<学ぶ段の部品>`）。シーンごとに送るのは、E041と同じ944個（1,888 B）。
- λ = 0.002・0.008・0.0006 × 3シーン × seed 0・1。seedは、符号化の段だけを変える（Scaffold-GSの段と学ぶ段はseed 0）。
- 結果を見る前に決めたこと（調整しない）：
  - シーンの選び方と数（6 ＋ 18）、飛ばす規則、λの割り当て。
  - 学ぶ段の設定（E041と同じ）。

## 判定基準（事前固定）

- 指標：実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS。3シーンの平均曲線どうしのBD-rate（PCHIP、共通区間）。2 seedの平均曲線で判定する（§6）。
- **H46-S**（学ぶデータの量）：PD24 vs PD6で、PSNRのBD-rate ≤ −0.5%、かつSSIM・LPIPSのBD-rate ≤ 0。PD6のseed 1は[E043](E043_two_seeds.md)（part a）。
- **H46-D**（データを増やしたときの辞書の効き目）：PD24 vs P24で、PSNRのBD-rate ≤ −0.5%、かつSSIM・LPIPSのBD-rate ≤ 0。
- **H46**（O3との比べ）：PD24 vs O3で、PSNRのBD-rate ≤ −1%、かつSSIM・LPIPSのBD-rate ≤ 0。
- 判定は、比べる系の18 runずつが揃った時点で行う。外れ値は除外しない。

記述（判定に使わない）：
- P24 vs P6、P24 vs O3、seedごと・シーンごとのBD-rate。
- 選んだシーンと飛ばしたシーン。
- 学ぶ段：時間、最大のGPUメモリとRAM、各シーンの結果とlatentのチャネル、辞書の使われ方（[`dict_usage`](../../src/gsclab/probes/dict_usage.py)）と、シーンをまたいだ使われ方（[`dictionary_use`](../../src/gsclab/analysis/dictionary_use.py)）。
- 開発用のrun：streamごとのバイト、latentのチャネル、辞書の使われ方と、学ぶ段の24シーンとの重なり。

## 実行

- 試運転（判定に使わない）：[`scripts/train/trial_E046.sh`](../../scripts/train/trial_E046.sh)。解像度1/4・600回で、次を回す。
  - 新しいシーンの候補の先頭の、Scaffold-GSの段。
  - そのシーンとE041の1つ目のシーン（E041の試運転のScaffold-GS）での、PDの学ぶ段。評価の視点をuint8で持つ、変えたコードを通す。
  - counterの開発用のrun（その部品を固定し、送らない）。
  - 台帳（成分の合計が`scene.bin`の実バイトと一致）と`decode_check`を確かめ、学ぶ段の最大のRAMを書く。
- キューは2つに分ける（[`scripts/train/run_E046.sh`](../../scripts/train/run_E046.sh)を読み込む）。
  - tmux `e046a`、[`queue_E046a.sh`](../../scripts/train/queue_E046a.sh)：試運転 → 新しい18シーンのScaffold-GS 15K → PD24の学ぶ段 → PD24の18 run。
  - tmux `e046b`、[`queue_E046b.sh`](../../scripts/train/queue_E046b.sh)：PD24の学ぶ段が終わるまで、GPUを求めずに待つ → P24の学ぶ段 → P24の18 run。
  - runの順：seed 0の9 run（λ0.002・0.008・0.0006 × counter・kitchen・bonsai）→ seed 1の9 run。
- GPUの予約：
  - Scaffold-GS 15K：6.0 GB（止まったら9.0 GB）。
  - 学ぶ段：12.0 GB（止まったら15.0 GB、次に18.0 GB）。空きのRAMが24 GiB以上になってから始める。
  - 開発用のrun：E041と同じ（counter 7.8・kitchen 9.0・bonsai 9.6 GB、止まったら1.5 GB足す）。
  - `dict_usage`：1.5 GB。
- GPUの順番（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)）：軸の組の最後（E047の次）に、e046a・e046bの順で入れる。
- 集計：[`gsclab.analysis.more_scenes`](../../src/gsclab/analysis/more_scenes.py)（キューが各runの後に更新する）。PD24・P24のrunの場所は、[`two_seeds`](../../src/gsclab/analysis/two_seeds.py)に登録した。

## 経過（記述。判定は、比べる系の18 runずつが揃ってから）

- 2026-11-23 19:06、事前登録した。
- 19:15、キューを入れた（tmux `e046a`・`e046b`）。part aの試運転（4 GB）は、GPUの順番（E047の後）を待つ。part bは、PD24の学ぶ段が終わるまで、GPUを求めずに待つ。
- 21:13、試運転を、E047の試運転の次に、E039より先に回すことにした（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)。試運転が始まるまでの間だけ。理由は[E047](E047_geo_context.md)の21:13の項）。始まったら、元の順番に戻す。新しい18シーンのScaffold-GSと学ぶ段は、元の順番（E047の後）で回る。
- 21:24、試運転が始まった（新しいシーンは、候補の1つ目の4309efd5678aa6cf）。21:25、順番を元に戻した。
- 21:37、試運転が通った。
  - 新しいシーンのScaffold-GS（1/4解像度、600回）は、37,239 anchor。最大0.22 GiB。
  - 2シーン（E041の試運転の1つ目と、新しいシーン）の学ぶ段は、最大0.72 GiB。RAMは最大2.38 GiB。
  - counter（1/4解像度、共有の部品を送らない）は、最大3.32 GiB（上限の4 GBの中）。
  - 3つの符号化したシーンで、台帳と`decode_check`が通った。新しいシーンのposition scalingの最大の誤差は0.501 step（許す幅は0.5 + 0.001）。
  - part aは、新しい18シーンのScaffold-GS 15K（6.0 GB）で、GPUの順番（E047の後）を待つ。
- 11-24 18:08ごろ〜11-25 03:30、マシンが止まった。03:36にキューを入れ直した（[研究ログ](../research_log/2026-11-25_outage_and_shared_prior_verdict.md)）。この実験は、まだGPUの順番を待っていた。
- 11-27 02:52、part aが、新しいシーンのScaffold-GS 15Kを始めた（6.0 GB。E039のキューが終わって空いた分）。14:20までに9シーンが終わった（1シーン20〜60分。最後は10:15）。残りの9シーンは、E047の開発用のrun（2本）の横で、6.0 GBの空きを待つ（記録は11-27 14:2xにまとめて書いた）。
- 11-28 10:44、10シーン目と11シーン目が終わっていた（11-27 16:12〜16:29の9c3d26601abb53e0、W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rn24m8q8)。11-28 01:21〜01:44の91cbb9034c5e98c1、W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/afsgpmp1)）。
  - どちらも、E047のキューがrunの間に回す1.5 GBのprobeの間に入った（gpuroomの順番の小さな穴。[研究ログ](../research_log/2026-11-27_shared_prior_ablation_verdict.md)の11-27の項）。E047のpart aの次のrunは、そのScaffold-GSが終わるまで待った（16:40と01:45に始まった）。GPUは使われ続けた。
  - 残りは7シーン。
- 11-29 16:2x、12〜17シーン目を記録した（11-28 11:30〜11-29 16:10は、この作業のセッションが切れていて、記録していなかった）：97ebd5b6（11-28 10:59〜11:29、W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/x2osb8cy)）、6afe586b（15:01〜15:20、W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3imwlal9)）、8ba59827（19:06〜19:21、W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/la506vzy)）、a607ec45（11-29 07:57〜08:33、W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ddf39hwx)）、04cfe5a3（11:26〜12:03、W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/scu75hjz)）、4ab759fd（15:04〜16:08、W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1ykbpq6a)）。12〜16シーン目は、E047のpart aがGDのrunの後に回すprobeの間に入った（同じ穴）。17シーン目は、E047のpart aが終わった後（11-29 15:04）の空きに入った。
  - 18シーン目（03a68164dbf4bd43）は、11-29 16:09に始めたが、GPUを開くところで止まった（WSL2のGPUの仮想化の層が、Windows側の応答を待った。16:2xに学習が進み始めた。[研究ログ](../research_log/2026-11-29_geo_context_verdict.md)）。
- 11-29 16:27、GPUの順番で、[E049](E049_geo_dict_norm.md)を、この実験の前に移した（理由はE049の経過と[研究ログ](../research_log/2026-11-29_geo_context_verdict.md)）。part aのPD24の学ぶ段は、E049が始まった後の空きを待つ。判定基準は変えていない。
- 16:36ごろのWSLの立ち上げ直しで、18シーン目のScaffold-GSが止まった（15,000回のうち2,598回）。logを`logs/failed_runs/E046/`に残してフォルダを消し、16:42に初めからやり直した。17:03に終わった（W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kcgfsrfq)）。
- 16:48、GPUの順番で、[E037](E037_feature_slices.md)と[E043](E043_two_seeds.md)のpart cを、この実験の前に移した（理由は[E048](E048_dict_prior_adapted.md)の16:48の項）。判定基準は変えていない。
- 18:5x、候補の先頭の18シーンのScaffold-GS 15Kが揃ったが、そのうち4シーンはanchorが40万個を超えた：1fef1907（420,574）、a693bcc2（492,528）、ee181980（403,278）、91cbb903（476,763）。事前に決めた規則（方法の「学ぶシーン」）で、この4シーンは飛ばす。選んだのは14シーン（anchorは55,580〜386,087）。
  - 規則どおり、候補の19番目（16882ecb）から、選んだシーンが18になるまで続ける（少なくともあと4シーン）。キューは、19番目のScaffold-GS（6.0 GB）で、GPUの順番（E049・E037・E043のpart cの後）を待っている。
  - 気づいたのが遅れた：これまでの経過で「18シーン目」と書いたのは、Scaffold-GSを回した順の数で、選んだシーンの数ではない。飛ばすかどうかは、キューが次のシーンを選ぶとき（[`gsclab.dl3dv`](../../src/gsclab/dl3dv.py)の`select`）に決まる。キューは規則どおりに動いていた。
  - 飛ばした4シーンのScaffold-GSは消さずに残す（`outputs/E046/scaffold15k/dl3dv/`）。`outputs/E046/scenes.json`に、飛ばしたシーンとして書かれる。
- 19:1x、[E051](E051_pretrain_seed.md)を事前登録し、GPUの順番で、この実験の前（E043のpart cの後）に入れた。H46-S（PD24 vs PD6）とH46-D（PD24 vs P24）は、学ぶ段1回どうしの比べなので、E051で測る学ぶ段どうしの差と並べて読む。この実験の判定基準は変えない。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.more_scenes` が自動生成。開発用の3シーン × 3レート × 2 seed）

BD-rate（runの数：O3 seed 0：9/9、O3 seed 1：9/9、PD seed 0：9/9、PD seed 1：9/9、P seed 0：9/9、P seed 1：9/9、PD24 seed 0：0/9、PD24 seed 1：0/9、P24 seed 0：0/9、P24 seed 1：0/9）：

| 比較 | seed 0：PSNR / SSIM / LPIPS | seed 1 | 2 seedの平均曲線 | 判定 |
|---|---|---|---|---|
| H46-S：PD24 vs PD（PSNR BD ≤ -0.5%、SSIM・LPIPS ≤ 0） | — | — | — | 揃ってから |
| H46-D：PD24 vs P24（PSNR BD ≤ -0.5%、SSIM・LPIPS ≤ 0） | — | — | — | 揃ってから |
| H46：PD24 vs O3（PSNR BD ≤ -1%、SSIM・LPIPS ≤ 0） | — | — | — | 揃ってから |
| 記述（辞書なしで学ぶシーンを増やす）：P24 vs P | — | — | — |  |
| 記述（辞書なしの24シーン vs O3）：P24 vs O3 | — | — | — |  |

シーンごとのBD-rate（2 seedの平均曲線、記述。PSNR / SSIM / LPIPS）：

| 比較 | counter | kitchen | bonsai |
|---|---|---|---|
| PD24 vs PD | — | — | — |
| PD24 vs P24 | — | — | — |
| PD24 vs O3 | — | — | — |
| P24 vs P | — | — | — |
| P24 vs O3 | — | — | — |

- 新しい18シーンの選び方の記録：Scaffold-GS 15Kが揃ってから

- PD24の学ぶ段：まだ終わっていない
- P24の学ぶ段：まだ終わっていない

同じ点の比べ（seed 0。PSNR / MB）：

| シーン | λ | O3 | PD | P | PD24 | P24 | サイズ PD24/PD − 1 | ΔPSNR PD24 − PD | streamの差 PD24 − PD（特徴 / offset / Gaussのスケール / 位置のスケール / latent / 確率モデル、KB） | W&B（PD24 · P24） |
|---|---|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 29.834 / 5.580 | 29.847 / 5.671 | 29.819 / 5.633 | — | — | — | — | — | — · — |
| counter | 0.002 | 29.412 / 3.110 | 29.465 / 3.146 | 29.455 / 3.128 | — | — | — | — | — | — · — |
| counter | 0.008 | 27.766 / 1.092 | 28.268 / 1.071 | 28.143 / 1.073 | — | — | — | — | — | — · — |
| kitchen | 0.0006 | 31.788 / 5.985 | 31.787 / 6.149 | 31.761 / 6.140 | — | — | — | — | — | — · — |
| kitchen | 0.002 | 31.180 / 2.955 | 31.130 / 3.058 | 31.125 / 3.069 | — | — | — | — | — | — · — |
| kitchen | 0.008 | 29.370 / 0.978 | 29.217 / 0.954 | 28.807 / 0.960 | — | — | — | — | — | — · — |
| bonsai | 0.0006 | 33.015 / 4.875 | 32.940 / 5.071 | 32.975 / 5.060 | — | — | — | — | — | — · — |
| bonsai | 0.002 | 32.349 / 2.509 | 32.255 / 2.572 | 32.243 / 2.602 | — | — | — | — | — | — · — |
| bonsai | 0.008 | 30.413 / 0.950 | 30.165 / 0.941 | 30.117 / 0.919 | — | — | — | — | — | — · — |

同じ点の比べ（seed 1。PSNR / MB）：

| シーン | λ | O3 | PD | P | PD24 | P24 | サイズ PD24/PD − 1 | ΔPSNR PD24 − PD | streamの差 PD24 − PD（特徴 / offset / Gaussのスケール / 位置のスケール / latent / 確率モデル、KB） | W&B（PD24 · P24） |
|---|---|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 29.859 / 5.577 | 29.789 / 5.652 | 29.854 / 5.886 | — | — | — | — | — | — · — |
| counter | 0.002 | 29.484 / 3.081 | 29.514 / 3.131 | 29.555 / 3.429 | — | — | — | — | — | — · — |
| counter | 0.008 | 28.362 / 1.076 | 28.156 / 1.061 | 28.631 / 1.311 | — | — | — | — | — | — · — |
| kitchen | 0.0006 | 31.647 / 5.993 | 31.555 / 6.125 | 31.700 / 6.346 | — | — | — | — | — | — · — |
| kitchen | 0.002 | 31.029 / 2.955 | 31.008 / 3.065 | 31.156 / 3.369 | — | — | — | — | — | — · — |
| kitchen | 0.008 | 29.420 / 0.958 | 29.096 / 0.925 | 29.743 / 1.228 | — | — | — | — | — | — · — |
| bonsai | 0.0006 | 33.034 / 4.873 | 32.942 / 5.047 | 33.098 / 5.418 | — | — | — | — | — | — · — |
| bonsai | 0.002 | 32.303 / 2.512 | 32.125 / 2.543 | 32.441 / 2.864 | — | — | — | — | — | — · — |
| bonsai | 0.008 | 30.539 / 0.958 | 30.003 / 0.903 | 30.886 / 1.173 | — | — | — | — | — | — · — |

latentのチャネルと辞書の使われ方（記述。潰れたチャネル：1 KB未満。学ぶ段の24シーンとの重なり：その平均の注意とのBhattacharyya係数。共通の項目：24シーンのうち12シーン以上が使う項目）：

| シーン | λ | seed | 潰れたch O3 / PD / P / PD24 / P24 | PD24のlatent（KB、ch 0〜3） | PD24の辞書：実質の項目 / 最上位の割合 / 文脈のRMS比 | 学ぶ段の24シーンとの重なり / 共通の項目への重み |
|---|---|---|---|---|---|---|

<!-- results:end -->
