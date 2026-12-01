# E047：外部の辞書を、どのシーンでも意味が同じ量で問い合わせる — 復号済みのanchorの並びと、典型的な局所構造の辞書（G・GM・GD、2 seed）

- 作成：2026-11-23 16:32（E041の共有の部品を学ぶ段の結果を見てから。目的・仮説・判定基準は結果を見る前に固定） / 状態：完了。H47・H47-Dは成立（2026-11-29）、H47-Gは不成立（2026-12-01）
- 位置付け：
  - 新テーマの軸（DCAEのように、外部の辞書を符号器と復号器に持たせ、コンテクストモデルを豊かにする）。肝は、辞書の問い合わせとその出力を、シーンをまたいで意味が同じ空間に置くこと（§7の整理、2026-11-22 11:35）。
  - E033・E041の辞書は、COSAの文脈c（座標のMLPとシーンごとのlatent）で問い合わせる。cの意味はシーンごとに違う。E041は、共有の確率モデルそのものを写す先の空間にした（シーンの属性が、共有の分布に合わせて作られる形）。
  - [E033](E033_dict_context.md)（シーンごとの辞書を融合した文脈に入れる）は、seed 0でH33成立（PSNRのBD-rate −3.30%）。ただし得はcounterのλ0.008の1点に大きく寄り（O3がE023で公式から外れた点）、点ごとの特徴のstreamの差は、latentのチャネルの潰れ方の差とそろって動いた。辞書の項は文脈cの関数なので、新しい情報は足さない。この実験の問い合わせ（復号済みのanchorの並び）は、cの座標の層が各anchor自身の位置からは作りにくい、まわりの形の情報を持つ（下の下調べのR²）。
  - [E041](E041_shared_prior.md)の学ぶ段（2026-11-23 16:16に終わった）：DL3DVの6シーンで学んだ共有の辞書（128項目）は潰れなかった（各シーンの実質の項目は14.0〜72.4）。シーンをまたいで一部の項目を共通に使った（6シーンを合わせた実質の項目58.9、6シーンすべてが使う項目11）。この実験の辞書も同じ大きさで、同じ手順で学ぶ。
  - この実験は、問い合わせの空間そのものを、どのシーンでも意味が同じ量にする：復号済みのanchorの並び。COSAは、属性より先に、anchorの格子の座標を損失なしで符号化する。符号器と復号器は、属性を符号化する前に、同じanchorの集合を持つ。COSAの確率モデルは、各anchor自身の位置（滑らかな座標のMLP）しか見ず、まわりのanchorの形を使っていない。
  - 記述子（[`gsclab.models.anchor_geometry`](../../src/gsclab/models/anchor_geometry.py)）：シーンのanchorの間隔（最も近いanchorまでの距離の中央値）を単位にし、5つの尺度で、まわりのanchorの数・分布の広がりの3つの固有値・重心までの距離を測る（25個の数）。向きによらず、anchorの順番によらない（整数のモーメントで、復号器も同じ値を作る）。
  - 文献（[2026-11-23_geometry_context.md](../literature/2026-11-23_geometry_context.md)）：
    - LG-HCC（3DGS、Scaffold-GSの上）：近傍のanchorの相対位置を確率モデルに入れる部品で、Deep Blendingのサイズが−4.8%（+0.10 dB）。部品はシーンごとに学んで送り、近傍の復号済みの属性も読む。
    - DALD-PCAC（点群の属性の可逆圧縮）：最近傍の間隔で正規化した局所の記述子を、データセットで1回学び、学習に使っていない点群に使う。G-PCC比で約9〜15%。
    - この実験は、復号済みの位置だけから作る記述子を、シーンごとに学ぶ（G）か、シーンをまたいで学んで送らない（GM・GD）かを比べる。
  - E034（学習なしの調査）では、近傍の文脈（V3）と2パス（V4）は、学習済みの属性に後から足すと、どちらもファイルの約0.35%だった。学習の中で属性が作り直される分は、学習のrunでしか測れない。
  - 下調べ（判定に使わない。学習なしの調べは学習の結果を予測しない、E034・E036・E040）：counter λ0.002のO3の復号済みanchorで、小さなMLPが説明できる分散（R²）は、log位置スケールで位置だけ0.31・記述子0.54、Gaussのスケールで0.48・0.65、offsetの広がりで0.06・0.08（[`geo_information`](../../src/gsclab/probes/geo_information.py)）。記述子は、anchorの大きさの情報を持つ。
- 開発用のシーン：counter・kitchen・bonsai（§7）。

## 方法

### モデル（[`gsclab.models.cosa_orbit_geo`](../../src/gsclab/models/cosa_orbit_geo.py)、土台はO3＝Orbit-T）

- COSAの座標の文脈を、g = 座標の層(xyz) + P(e′)にする。
  - e = E(記述子)：幾何の符号器（25 → 32 → 32、GELU）。
  - 辞書のブロック（GDだけ）：e′ = e + FFN(softmax(e W_Q (D W_K)ᵀ / τ) D)。D は128 × 32、FFNの幅64、FFNの最後の層は0から始める（DCAEと同じ形、E033・E041と同じ大きさ）。
  - P（32 → 24）：シーンごとの写像。gの空間（シーンごとに学ばれる）に、共通の空間の量を写す。0から始めるので、学習はO3から始まる。
  - gは、latentの確率モデルと、latentと融合した後のすべての属性の確率モデルに入る。
- 記述子は、anchorの集合が変わるたび（読み込み、maskの確定、復号）に、格子の座標から作り直す。
- 系：

  | 系 | 中身 | 送る重み | run |
  |---|---|---|---|
  | O3 | Orbit-T | — | E023（seed 0）、[E039](E039_o3_seed_reference.md)（seed 1） |
  | **G** | O3 ＋ シーンごとに学ぶ幾何の符号器とP（辞書なし） | 2,680個（5,360 B） | 新規 18 run |
  | **GM** | O3 ＋ DL3DVで学んだ幾何の符号器（固定、送らない）＋ シーンごとのP | 792個（1,584 B） | 新規：学ぶ段1回 ＋ 18 run |
  | **GD** | O3 ＋ DL3DVで学んだ幾何の符号器と辞書（固定、送らない、12,225個）＋ シーンごとのP | 792個（1,584 B） | 新規：学ぶ段1回 ＋ 18 run |

### 共有の部品を学ぶ（[`gsclab.models.cosa_geo_pretrain`](../../src/gsclab/models/cosa_geo_pretrain.py)）

- E041と同じ手順（[`cosa_prior_pretrain`](../../src/gsclab/models/cosa_prior_pretrain.py)の繰り返しをそのまま使う）。DL3DVの同じ6シーン、E041が学んだ公式のScaffold-GS 15K、同じλの割り当て、30,000回、seed 0。
- 違い：各シーンはO3（Orbit-T）で、COSAの確率モデルはすべてシーンごと。共有するのは、幾何の符号器（GM）、または幾何の符号器と辞書（GD）だけ。各シーンは自分のPを持つ。
- 学ぶ段は、GM6・GD6それぞれseed 0の1回（E041・E045と同じ）。開発用のrunのseedは、符号化の段だけを変える。

## 判定基準（事前固定）

- 指標：実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS。3シーンの平均曲線どうしのBD-rate（PCHIP、共通区間）。2 seedの平均曲線で判定する（§6）。
- **H47**（主）：GD vs O3で、PSNRのBD-rate ≤ −1%、かつSSIM・LPIPSのBD-rate ≤ 0。
- **H47-D**（辞書の効き目）：GD vs GMで、PSNRのBD-rate ≤ −0.5%、かつSSIM・LPIPSのBD-rate ≤ 0。
- **H47-G**（復号済みの並びの効き目）：G vs O3で、PSNRのBD-rate ≤ −1%、かつSSIM・LPIPSのBD-rate ≤ 0。
- 判定は、比べる系の18 runずつが揃った時点で行う。外れ値は除外しない。

記述（判定に使わない）：GM vs G（共有して送らないことと、シーンごとに学ぶこと）、GM vs O3、seedごと・シーンごとのBD-rate、streamごとのバイト、latentのチャネルの使い方、辞書の使われ方（[`dict_usage`](../../src/gsclab/probes/dict_usage.py)、GDの開発用のrunと、GD6の学ぶ段の各シーン）とシーンをまたいだ使われ方（GD6の6シーン、[`dictionary_use`](../../src/gsclab/analysis/dictionary_use.py)）、学ぶ段のDL3DVの各シーンの結果。

## 実行

- 試運転（判定に使わない）：[`scripts/train/trial_E047.sh`](../../scripts/train/trial_E047.sh)。解像度1/4・600回で、counterのG、DL3DVの2シーンでのGDの学ぶ段、counterのGD。台帳（成分の合計が`scene.bin`の実バイトと一致）と`decode_check`を確かめる。
- キューは2つに分ける（[`scripts/train/run_E047.sh`](../../scripts/train/run_E047.sh)を読み込む）：
  - tmux `e047a`、[`queue_E047a.sh`](../../scripts/train/queue_E047a.sh)：試運転 → GD6の学ぶ段 → GDの18 run。
  - tmux `e047b`、[`queue_E047b.sh`](../../scripts/train/queue_E047b.sh)：試運転が通るまでGPUを求めない → GM6の学ぶ段 → GMの18 run → Gの18 run。
  - runの順：seed 0の9 run（λ0.002・0.008・0.0006 × counter・kitchen・bonsai）→ seed 1の9 run。
  - GPUの予約：学ぶ段は7.0 GB（落ちたら9.0 GB。E041の学ぶ段の最大は4.9 GiB）。開発用のrunはO3の見込みの値（counter 7.8・kitchen 9.0・bonsai 9.6 GB、落ちたら1.5 GB足す）。`dict_usage`は1.5 GB。
  - GPUの順番（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)）：軸の組の最後（E039の次）に、e047a・e047bの順で入れる。
- 集計：[`gsclab.analysis.geo_context`](../../src/gsclab/analysis/geo_context.py)（キューが各runの後に更新する）。G・GM・GDのrunの場所は[`two_seeds`](../../src/gsclab/analysis/two_seeds.py)に登録する。

## 経過（記述。判定は、比べる系の18 runずつが揃ってから）

- 2026-11-23 16:32、事前登録した。
- 16:41、キューを入れた（tmux `e047a`・`e047b`）。part aの試運転（4 GB）は、GPUの順番（E039の後）を待つ。part bは、試運転が通るまでGPUを求めずに待つ。
- 19:06、学ぶ段の繰り返し（[`cosa_prior_pretrain`](../../src/gsclab/models/cosa_prior_pretrain.py)）のRAMを、数値を変えずに減らした（[E046](E046_more_scenes.md)の24シーンのため）。この実験の試運転と学ぶ段も、このコードで回る。
- 21:13、試運転を、E039より先に回すことにした（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)。試運転が始まるまでの間だけ）。
  - E039（7.8 GB）は、E041とE045がこの先何時間も使う空きを待っていて、すぐには始まらない。試運転（4 GB、判定に使わない）は、その2つの横に入り、E039より前のキューを遅らせない。
  - GPUの計算は、2つのjobでほぼ埋まっている（SMの使用率は20秒の平均で93%）。試運転の間は、ほかの2つが少し遅くなる。
  - 試運転が始まったら、順番を戻す（次にE046の試運転を同じように先に回し、それが始まったら元の順番に戻す）。
- 21:14、試運転が始まった。
- 21:22、試運転が通らなかった（メモリの上限）。
  - GとGDのcounter（1/4解像度）が、最初のrateの計算で、上限の4 GB（3.99 GiB）を超えた（3.9 GiB確保した所で、38 MiBを確保できなかった）。GPUそのものには空きがあった。
  - 2シーンの学ぶ段は通った（最大0.79 GiB）。
  - メモリはanchorの数で決まり、解像度ではほとんど決まらない（counterは302,688 anchor）。O3はcounterの全解像度で最大4.44 GiB。幾何の符号器と辞書の注意は、すべてのanchorの大きさのテンソルを足す。
  - 試運転の上限を6 GBにした（[`trial_E047.sh`](../../scripts/train/trial_E047.sh)。判定に関わる設定は変えていない）。part aのキューを入れ直した（21:23）。学ぶ段の結果はそのまま使い、GとGDだけをやり直す。
  - 開発用のrunの予約（counter 7.8 GB、kitchen 9.0 GB、bonsai 9.6 GB。足りなければ1.5 GB足してやり直す）は、そのまま。試運転の最大のメモリを見て、足りるかを確かめる。
  - やり直しの試運転も、始まるまでの間だけ、E039より先に回す（E046の試運転が始まって順番が戻った後）。
- 23:58、やり直しの試運転が始まった（E041がbonsaiからcounterのrunに移り、6 GBの空きができた）。順番を元に戻した。
- 11-24 00:11、試運転が通った（判定に使わない）。
  - 最大のGPUメモリ：Gは3.87 GiB確保（4.62 GiB予約）、GDは3.88 GiB確保（4.47 GiB予約）。4 GBで止まったのは、確保の量そのものより、断片化で予約が上限を超えたため。
  - 送る確率モデル：Gは44,368 B（COSAの確率モデル＋幾何の符号器と写像P）。GDと学ぶ段の2シーンは40,592 B（共有の幾何のブロックは送らない）。
  - G・GD・学ぶ段の2シーンの4つで、台帳と`decode_check`が通った。
  - 開発用のrunの予約（O3の見込み＋1 GB。counterは7.8 GB）は、そのままにする。辞書がGに足す分は、1/4解像度で0.01 GiB。O3は、counterの全解像度で最大4.44 GiB。足りなければ、1.5 GB足してやり直す仕組みがある。
  - part aはGD6の学ぶ段、part bはGM6の学ぶ段（どちらも7.0 GB）で、GPUの順番（E039の後）を待つ。
  - 評価の視点もuint8で持ち、評価のときだけCPUでCOSAのfloat32に戻す（1ビットも違わないことをテストで確かめた）。シーンを読み込んだ後に、解放済みのヒープを返す。
  - 学習の視点は、これまでどおりGPUでfloat32に戻す（E041・E045と同じ。COSAのfloat32と1 ulp違う値がある）。
  - 学ぶ段の記録に、最大のRAMを足した。判定の規則は変えていない。
- 11-24 18:08ごろ、マシンが止まった（この実験は、まだGPUの順番を待っていた）。11-25 03:30に立ち上がり、03:36にキューを入れ直した（[研究ログ](../research_log/2026-11-25_outage_and_shared_prior_verdict.md)）。
- 11-25 03:37、part aのGD6の学ぶ段が、順番より先に始まった（7.0 GB）。
  - 13のキューを同じ秒に入れ直したため、`gsclab.gpuroom`の競り合いの不具合が出た。E039の予約のファイルが、part aの数え始めと、状態のロックの間に書かれ、どこにも数えられなかった。そのため、順番で前にいるE043のpart aがいたのに、part aが通った。
  - 03:44に、part aのキューを止め（学ぶ段は7分で、結果に使わない）、`gsclab.gpuroom`を直して（予約のファイルを、ロックの中で一度だけ数える）、キューを入れ直した。GD6の学ぶ段は、自分の順番で初めからやり直す。
- 11-26 13:27、part aのGD6の学ぶ段を始めた（7.0 GB。E045のキューが終わって空いた分）。23:08、part bのGM6の学ぶ段を始めた（7.0 GB）。（ここから下は、11-27 14:2xにまとめて書いた。）
- 23:18、GD6の学ぶ段が終わった（9.47時間、最大のGPUメモリ5.20 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/l97l6bew)）。DL3DVの6シーンで、台帳と`decode_check`が通った。送る確率モデルは、どのシーンも40,592 B。
- 11-27 02:52、GDの開発用のrun（seed 0）を始めた（counter λ0.002から）。10:16までに、λ0.002の3本が終わった。
- 10:21、GM6の学ぶ段が終わった（11.10時間、最大のGPUメモリ4.33 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/k0tjx17c)）。6シーンで台帳と`decode_check`が通った（送る確率モデルは40,592 B）。10:22、GMの開発用のrun（seed 0）を始めた。
- 14:21、**GDの辞書が、1つの項目に潰れていた**（記述。判定の規則は変えない）。
  - 学ぶ段の6シーンと、GDの開発用の3本（λ0.002）で、すべてのanchorの注意が、同じ項目（42番）に1.00で集まる（実質の項目1.0、anchorごとの実質の項目も1.0）。辞書のブロックは、どのanchorにも同じベクトルを足すだけになり、anchorごとの情報を足さない。GDは、GMに定数のずれを足したものに近い。
  - 確かめたこと（counter λ0.002、GDとGM。[`gsclab.probes.geo_spread`](../../src/gsclab/probes/geo_spread.py)で、幾何の埋め込みeと注意のlogitを測った）：
    - 正規化した記述子は、anchorで十分に動く（次元ごとの標準偏差の平均0.77）。eも動く（GDで、anchorにわたる平均のノルム20.7に対して、標準偏差のノルム13.7。GMでは17.5と7.9）。入力の正規化の不具合ではない。
    - GDの注意のlogitは、1位と2位の差が平均30.7（最小8.2）。softmaxは実質1つの項目しか選ばない。すべてのanchorで、1位は42番。
    - eは、anchorに共通の成分（平均）が、ばらつきより大きい。問い合わせq = e W_Qを正規化していないので、共通の成分に向いた1つの項目が、どのanchorでも勝つ、という読みと合う（学ぶ段の途中で潰れた）。
  - 事前登録のとおり、GD・GMの18本ずつと、Gの18本を回す。H47-D（GD vs GM）は、この潰れ方のまま判定する。
  - 次の形の材料：問い合わせを正規化する（eの平均を引く、LayerNorm）、注意の使われ方に正則化をかける、など。辞書の項目を「過不足なく働かせる」ことが、ここでは具体的な設計の課題になった。
- 16:10、λ0.002の点（seed 0。記述）：GDは3シーン、GMはcounterとkitchenが揃った（GMのkitchenは16:07に終わった。16:08にGMのbonsai λ0.002を始めた）。

  | シーン | O3：PSNR / MB | GM | GD | GD − GM | latentの使うch（O3 / GM / GD） |
  |---|---|---|---|---|---|
  | counter | 29.412 / 3.110 | 29.463 / 3.089（+0.051 dB、−0.69%） | 29.471 / 3.086（+0.059 dB、−0.77%） | +0.008 dB、−0.08% | 0,3 / 0,1 / 0,1,2 |
  | kitchen | 31.180 / 2.955 | 31.151 / 2.967（−0.029 dB、+0.41%） | 31.159 / 2.952（−0.021 dB、−0.09%） | +0.008 dB、−0.50% | 0,3 / 0,1 / 0,1,2 |
  | bonsai | 32.349 / 2.509 | — | 32.373 / 2.510（+0.024 dB、+0.04%） | — | 0,3 / — / 0,1 |

  - GMもGDも、O3から±0.8%・±0.06 dBの中にある。O3のseedだけの揺れ（1点で0.15 dB・2%まで、E039）の中である。
  - GDとGMの差は、latentのチャネルの差とそろって動く。counterとkitchenでは、GDがch 2も使い、latentが+22.7 KBと+35.9 KB、特徴が−17.3 KBと−42.9 KB。GDの辞書は定数を足すだけなので、この差は辞書の情報ではなく、runごとのlatentの潰れ方の違いと読む（E033・E039で見た動き）。
  - W&B：GM [counter](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hr566zoz)・[kitchen](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nmt7dw55)、GD [counter](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/d0xjtbws)・[kitchen](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/e9wyju7x)・[bonsai](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4n7o0hmi)。台帳と`decode_check`は、すべて通った。
- 19:20、GMのbonsai λ0.002が終わり（学習3.13時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gpbjzol8)。台帳と`decode_check`が通った）、λ0.002の3シーンがGM・GDとも揃った（seed 0。記述）。19:20、GMのcounter λ0.008を始めた（7.8 GB）。
  - bonsai：GMは32.240 dB / 2.515 MB（O3より−0.109 dB、+0.25%）。GD − GMは+0.133 dB、−0.20%。
  - ここでは、GMがch 0〜2を使い、GDがch 0・1だけを使う（counter・kitchenとは逆）。GD − GMのlatentは−33.8 KB、特徴は+25.3 KB。
  - 3シーンとも、GDとGMの差は、どちらがlatentのチャネルを多く使ったかとそろって動く（GD − GMは、counter +0.008 dB・−0.08%、kitchen +0.008 dB・−0.50%、bonsai +0.133 dB・−0.20%）。GDの辞書は定数を足すだけなので、runごとのlatentの潰れ方の違いと読む。
- 21:49、λ0.008の2本を記録した（seed 0。記述）。19:35にGDのkitchen λ0.008が終わり（学習2.89時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wh7rgu8a)）、19:37にGDのbonsai λ0.008を始めた（9.6 GB）。21:46にGMのcounter λ0.008が終わり（学習2.40時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qxbyig9q)）、21:47にGMのkitchen λ0.008を始めた（9.0 GB）。どちらも台帳と`decode_check`が通った。
  - counter λ0.008：GMは28.344 dB / 1.085 MB、GDは28.319 dB / 1.090 MB。O3のseed 0より+0.577 dBと+0.553 dB高い。ただ、この点はO3のseed 0が低かった点である（E039：O3のseed 1は、seed 0より+0.596 dB）。O3のseed 1と比べると、GMは−0.018 dB・+0.79%、GDは−0.043 dB・+1.27%。GD − GMは−0.025 dB・+0.47%（どちらもlatentのch 0・1だけを使う）。
  - kitchen λ0.008：GDは29.455 dB / 0.963 MB。O3のseed 0より+0.085 dB・−1.60%、seed 1より+0.035 dB・+0.47%で、O3の2つのseedの間にある。
  - ここまでのGM・GDのλ0.008の3本は、どれもlatentのch 0・1だけを使う（56.8〜64.2 KB）。O3は、seed 0のcounterで4チャネル（80.5 KB）、kitchenでch 0だけ（36.0 KB）、seed 1では2シーンとも4チャネル（91.7 KBと87.8 KB）。
- 11-28 10:45、夜の間のrunを記録した（記述。11-27 22:1xに、この作業のセッションが終わり（背景の見張りと、E050の試運転も止まった）、11-28 10:41に戻るまで、記録していなかった。キューは止まらずに動いた）。
  - GDのseed 0の9本が揃った（bonsai λ0.008が11-27 22:51、counter・kitchen・bonsaiのλ0.0006が01:18・04:39・08:12に終わった）。08:15に、GDのseed 1（counter λ0.002から）を始めた。
  - GMのseed 0は8/9（kitchen・bonsaiのλ0.008が00:24・03:26、counter・kitchenのλ0.0006が06:03・09:09に終わった）。09:11に、GMのbonsai λ0.0006を始めた。
  - どのrunも、台帳と`decode_check`が通った。
  - GD vs O3のseed 0のBD-rate（3シーンの平均曲線）：PSNR −4.58%、SSIM −4.85%、LPIPS −4.03%。シーンごと（PSNR）：counter −11.99%、kitchen −0.09%、bonsai −2.67%。判定は、2 seedの平均曲線で行う（GDのseed 1は0/9）。
  - 読むときの注意：
    - counterの得の多くは、λ0.008の1点から来る（O3のseed 0より+0.553 dB）。この点は、O3のseed 0が低い点である（E039）。
    - ただ、GDのseed 0を、O3のseed 1の曲線と比べても、PSNRのBD-rateは−4.46%（SSIM −2.77%、LPIPS −2.75%。seedをまたいだ比べで、事前登録の量ではない）。O3のseed 1 vs seed 0は−0.24%。GDのseed 0は、O3のどちらのseedの低い点（seed 0のcounter λ0.008、seed 1のkitchen λ0.0006・0.002）も踏んでいない。
    - この曲線は平らで（3つのλの間で、PSNRは1.5〜2.4 dB、サイズは5〜6倍しか変わらない）、同じサイズで平均+0.05 dBが、BD-rateの約4%にあたる。1点のseedの揺れ（0.13〜0.15 dB、E039）より小さい差が、BD-rateでは数%になる。GDのseed 1にも、低い点が出ることがある。
  - GMは、GDと同じように動く。GD − GMは、8点のうち7点で±0.04 dB以内（bonsai λ0.002だけ+0.133 dB）。GDの辞書は1項目に潰れていて、定数を足すだけなので、GDとGMの差が小さいのは、そのとおりである。もしGDの得が2 seedで残るなら、出どころは、共有の幾何の符号器（記述子と写像P）のほうで、辞書ではない。H47-G（G vs O3）とGM vs Gの記述で、共有するかどうかを分ける。
- 11:00、GDのseed 1の1本目（counter λ0.002）が終わった（学習2.65時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nv79mjh1)。台帳と`decode_check`が通った。記述）。
  - 29.508 dB / 3.075 MB。GDのseed 0より+0.037 dB・−0.37%、O3のseed 1より+0.024 dB・−0.21%、O3のseed 0より+0.095 dB・−1.14%。
  - latentはch 0・2・3を使う（GDのseed 0はch 0〜2、O3のseed 1は4チャネル）。辞書は、seed 1でも1つの項目に1.00で集まる（学ぶ段のGD6を固定して使うので、seedによらない）。
  - 10:59、E046のpart aのScaffold-GS（12シーン目、6.0 GB）が、E047のpart aのrunの間のprobeの間に入った（同じ穴、3回目）。E047のpart aの次のrun（GDのkitchen λ0.002、seed 1、9.0 GB）は、それが終わるまで待つ。
- 11-29 16:20、11-28 11:30〜11-29 16:10のrunを、まとめて記録した（この間、この作業のセッションが切れていて、記録していなかった。キューは止まらずに動いた）。どのrunも、台帳と`decode_check`が通った。
  - GDのseed 1の残りの8本：kitchen λ0.002（11-28 14:55に終わった）、bonsai λ0.002（19:04）、counter・kitchen・bonsaiのλ0.008（22:12、01:00、04:45）、λ0.0006（07:53、11:17、14:59）。15:04に、part aのキューが終わった（GDの18本が揃った）。
  - GM：seed 0のbonsai λ0.0006（11-28 12:46。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ddv8frs1)）と、seed 1の9本（11-28 15:27〜11-29 15:02）。GMの18本が揃った。
  - 11-29 15:05、part bがGの18本を始めた。1本目のcounter λ0.002 seed 0は、16:06に終わった（27.732 dB / 3.070 MB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/728rcezo)）。学習の最後の500回で崩れた（下の結論の「学習の最後の崩れ」）。GPUを1本で使ったので、学習は1.00時間だった。16:08に、kitchen λ0.002 seed 0を始めた。
  - GDの辞書は、開発用の18本のすべてで、実質の項目1.0000、最上位の項目の重み1.00（seedによらない。GD6を固定して使う）。
  - 11-29 16:09ごろから、WSL2のGPUの仮想化の層（dxgkrnl）が、Windows側の応答を待って止まり、新しくGPUを開くプロセス（E046の18シーン目のScaffold-GSの開始、`nvidia-smi`）が進まない。走っているGの学習は進んでいる。[研究ログ](../research_log/2026-11-29_geo_context_verdict.md)に書く。
- 11-29 16:36ごろのWSLの立ち上げ直しで、Gのkitchen λ0.002 seed 0が止まった（30,000回のうち10,243回）。logを`logs/failed_runs/E047/`に残して、フォルダを消した（[研究ログ](../research_log/2026-11-29_geo_context_verdict.md)）。
  - 16:41にキューを入れ直した。part bは、GM6の学ぶ段の6シーン（16:46まで）、GMの18本（16:53まで）、Gの1本目の台帳と`decode_check`を、CPUで確かめ直した。すべて通った。その間に、順番が後ろのE048のADの1本目が、先に空きを取った。
  - 18:50、ADの1本目が終わった空きで、Gのkitchen λ0.002 seed 0を、初めからやり直した（9.0 GB）。Gのrunの間には、GPUのprobeを回さない（probeはGDのrunの後だけ）。runの間の確かめ（CPU）のあいだも、part bは最後に取った空き（9.0 GB）をgpuroomの上で取っておく（claim）。順番が後ろのキューは、その分を残せないかぎり、その間に入れない。
- 19:1x、H47の再現（別のseedで学んだGD6b・GM6b）を、[E051](E051_pretrain_seed.md)として事前登録した。H47・H47-Dの判定は変えない。
- 21:12、Gのkitchen λ0.002 seed 0が終わった（学習2.29時間。E049の学ぶ段とGPUを分けたため。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ye2dg3dg)。台帳と`decode_check`が通った。記述）。
  - 31.179 dB / 2.945 MB。同じseed 0どうしの、同じサイズでの差（参照の曲線の傾きで、サイズの差をPSNRに直したもの）：O3より+0.004 dB（PSNR −0.000 dB、サイズ −0.32%）、GMより+0.037 dB、GDより+0.023 dB。
  - latentの潰れたチャネルは2つ（O3のseed 0と同じ）。
  - 21:12に、bonsai λ0.002 seed 0を始めた（9.6 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sxexwls0)）。
- 23:57、Gのbonsai λ0.002 seed 0が終わった（学習2.67時間。E049の学ぶ段とGPUを分けた。GMとGDのbonsaiの12本は2.74〜3.66時間だった。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sxexwls0)。台帳と`decode_check`が通った。記述）。
  - 32.304 dB / 2.513 MB。同じseed 0どうしの、同じサイズでの差：O3より−0.047 dB（PSNR −0.045 dB、サイズ +0.17%）、GMより+0.065 dB、GDより−0.071 dB。
  - latentの潰れたチャネルは1つ（ch 0・1・3を使い、計147.8 KB）。O3のseed 0は2つ（ch 0・3、103.7 KB）。
  - 23:57に、counter λ0.008 seed 0を始めた（7.8 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lbxu3meh)）。Gの残りは15本。
- 12-01 00:46、11-30 01:40〜23:17に終わったGの9本を記録した（この間、この作業のセッションが切れていて、記録していなかった。キューは止まらずに動いた。どのrunも、台帳と`decode_check`が通った。記述）。
  - seed 0の残りの6本（終わった時刻、W&B）：counter λ0.008（11-30 01:40、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lbxu3meh)）、kitchen λ0.008（04:03、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/btosstrg)）、bonsai λ0.008（07:26、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4t293z29)）、counter λ0.0006（10:10、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/e3mqwq2d)）、kitchen λ0.0006（12:47、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rr8tss7z)）、bonsai λ0.0006（15:47、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q9gpd6ct)）。Gのseed 0の9本が揃った。
  - seed 1の3本：counter λ0.002（18:11、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/e5m42bws)）、kitchen λ0.002（20:30、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/x2kagj9e)）、bonsai λ0.002（23:17、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/03ago5ts)）。23:19に、counter λ0.008 seed 1を始めた。Gの残りは、走っている1本を含めて6本。
  - 同じseedのO3との、同じサイズでの差（dB。λ0.0006・0.002・0.008の順）：
    - seed 0：counter +0.016・−1.665（Gの崩れた点）・+0.567（O3の崩れた点）、kitchen −0.030・+0.004・+0.145、bonsai +0.046・−0.047・+0.155。9点の平均−0.090（SE 0.207、正は6点）。崩れた2点を除く7点の平均は+0.041。
    - seed 1（λ0.002の3点）：+0.018・+0.082・+0.036。
  - G vs GM（同じseed、同じサイズ）：seed 0はcounter λ0.002の−1.726を除く8点が−0.017〜+0.116（平均+0.024）、seed 1の3点は+0.020・+0.043・+0.048。
  - seed 0どうしのBD-rate（自動の表）：G vs O3はPSNR +35.24%、SSIM +29.33%、LPIPS +18.60%。曲線が平らなので、崩れた1点の−1.7 dBが、BD-rateで数十%になる。H47-Gは、事前登録のとおり、2 seedの平均曲線で、外れ値を除かずに、18本が揃ってから判定する。
- 12-01 01:33、Gのcounter λ0.008 seed 1が終わった（学習2.20時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/e46odctf)。台帳と`decode_check`が通った。記述）。
  - 28.344 dB / 1.087 MB。同じseed 1どうしの、同じサイズでの差：O3より−0.028 dB（PSNR −0.018 dB、サイズ +0.98%）、GMより−0.033 dB、GDより−0.011 dB。latentの潰れたチャネルは2つ。
  - 01:35に、kitchen λ0.008 seed 1を始めた（9.0 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/n9do849o)）。gpuroomを直した後の最初の入れ替わりで、E052（9.0 GBを待つ）は入らなかった。Gの残りは、走っている1本を含めて5本。
- 12-01 04:32、Gのkitchen λ0.008 seed 1が終わった（学習2.92時間、E049のGDNの横で。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/n9do849o)。台帳と`decode_check`が通った。記述）。
  - 29.471 dB / 0.965 MB。同じseed 1どうしの、同じサイズでの差：O3より+0.041 dB（PSNR +0.051 dB、サイズ +0.70%）、GMより+0.031 dB、GDより+0.009 dB。latentの潰れたチャネルは1つ。
  - Gのseed 1の5点（λ0.002の3シーン、λ0.008のcounterとkitchen）の、同じサイズでの差の平均：O3より+0.030 dB、GMより+0.022 dB、GDより+0.007 dB。
  - 04:33に、bonsai λ0.008 seed 1を始めた（9.6 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/r7r9oeb4)）。Gの残りは、走っている1本を含めて4本。
- 12-01 08:13、Gのbonsai λ0.008 seed 1が終わった（学習3.63時間、E049のGDNの横で。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/r7r9oeb4)。台帳と`decode_check`が通った。記述）。
  - 30.540 dB / 0.960 MB。同じseed 1どうしの、同じサイズでの差：O3より−0.003 dB（PSNR +0.002 dB、サイズ +0.26%）、GMより+0.038 dB、GDより+0.010 dB。latentの潰れたチャネルは1つ。
  - Gのseed 1の6点（λ0.002とλ0.008の各3シーン）の、同じサイズでの差の平均：O3より+0.024 dB、GMより+0.025 dB、GDより+0.008 dB。
  - 08:15に、counter λ0.0006 seed 1を始めた（7.8 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7vqdvdu5)）。Gの残りは、走っている1本を含めて3本（λ0.0006の3シーン）。入れ替わりの間、E052は待った。
- 12-01 11:01、Gのcounter λ0.0006 seed 1が終わった（学習2.72時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7vqdvdu5)。台帳と`decode_check`が通った。記述）。
  - 29.810 dB / 5.535 MB。同じseed 1どうしの、同じサイズでの差：O3より−0.044 dB（PSNR −0.049 dB、サイズ −0.76%）、GMより−0.117 dB、GDより−0.043 dB。latentの潰れたチャネルはない。量子化のスケールの落ちは−0.12（25,000→30,000回でPSNR +0.04 dB）。
  - Gのseed 1の7点の、同じサイズでの差の平均：O3より+0.015 dB、GMより+0.004 dB、GDより+0.000 dB。
  - 11:03に、kitchen λ0.0006 seed 1を始めた（9.0 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/iz12lmss)）。Gの残りは、走っている1本を含めて2本。入れ替わりの間、E052は待った。
  - 09:33〜11:01の間に、この作業のセッションが一度切れた（見張りが止まった。切れた時刻は分からない）。その間に終わったrunはなく、キューは止まらずに動いた。
- 12-01 14:07、Gのkitchen λ0.0006 seed 1が終わった（学習3.04時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/iz12lmss)。台帳と`decode_check`が通った。記述）。
  - 31.545 dB / 5.944 MB。同じseed 1どうしの、同じサイズでの差：O3より−0.094 dB（PSNR −0.101 dB、サイズ −0.81%）、GMより−0.092 dB、GDより−0.071 dB。latentの潰れたチャネルはない。量子化のスケールの落ちは−0.06（25,000→30,000回でPSNR −0.06 dB）。
  - Gのseed 1の8点の、同じサイズでの差の平均：O3より+0.001 dB、GMより−0.008 dB、GDより−0.009 dB。
  - 14:08に、最後の1本、bonsai λ0.0006 seed 1を始めた（9.6 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/vaiw5kop)）。入れ替わりの間（14:08:01、e049だけが7.8 GBを持つ間）も、E052は待った。
- 12-01 23:57、14:11〜23:55を記録した（この間、この作業のセッションが切れていて、記録していなかった。キューは止まらずに動いた。記述）。
  - Gのbonsai λ0.0006 seed 1は17:26に終わった（学習3.26時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/vaiw5kop)。台帳と`decode_check`が通った）。32.996 dB / 4.856 MB。同じseed 1どうしの、同じサイズでの差：O3より−0.035 dB、GMより+0.006 dB、GDより−0.026 dB。latentの潰れたチャネルはない。
  - これでGの18本が揃った。part bのキューは17:27:58に終わった（exit 0）。空いた枠には、17:30:19に[E052](E052_end_of_training.md)が入った。

## 結論（H47とH47-D、2026-11-29 16:2x。H47-Gは、Gの18 runが揃ってから）

- **H47：成立**。GD vs O3の2 seedの平均曲線で、PSNRのBD-rate −3.73%、SSIM −3.28%、LPIPS −3.03%（基準：PSNR ≤ −1%、SSIM・LPIPS ≤ 0）。
  - seedごとにも基準を満たす：seed 0は−4.58%・−4.85%・−4.03%、seed 1は−2.49%・−1.71%・−1.91%。
  - シーンごと（2 seed、PSNR）：counter −7.95%、kitchen −1.27%、bonsai −2.71%。
  - 新テーマで、2 seedで成立した最初の仮説である。
- **H47-D：成立**（事前の規則のまま）。GD vs GMの2 seedの平均曲線で、PSNR −2.86%、SSIM −0.64%、LPIPS −0.38%。seed 0は−3.58%・−1.13%・−0.64%、seed 1は−2.18%・−0.15%・−0.14%。
- 読み（判定に使わない）：
  1. 得の出どころは、辞書の情報ではない。
     - GDの辞書は、学ぶ段の6シーンと開発用の18本のすべてで、全anchorの注意が同じ1項目に1.00で集まる。辞書のブロックは、どのanchorにも同じベクトルを足すだけで、写像Pへの入力に定数を足すのと同じである。
     - したがって、GD vs O3の得は、共有の幾何の符号器（復号済みのanchorの並びの記述子を読む部分）が、文脈gに足すものから来る。
     - GD vs GMの差（H47-D）は、2つの学ぶ段（GD6とGM6）が学んだ、共有の幾何の符号器の重みの違いから来る。学ぶ段は1回ずつなので、学ぶ段どうしの揺れの大きさは分からない。辞書が学ぶ段の途中まで働いていたこと（試運転の600回では潰れていなかった）が、符号器の学び方を変えた可能性はある。どちらにしても、H47-Dを「辞書の情報の効き目」とは読まない。
  2. GM vs O3（記述）：2 seedでPSNR −0.89%、SSIM −2.67%、LPIPS −2.66%。GM6の符号器でも、O3より良い方向にある。
  3. O3のcounter λ0.008 seed 0（E039から「seed 0の低い点」と呼んできた点）は、学習の最後の5,000回で崩れた点だった（下）。H47は、この点に頼らない：O3が崩れていないseed 1だけでも、GD vs O3は−2.49%。
  4. 得の大きさ（dBで見ると小さい）：
     - 同じλの点どうしでは、GDはO3より平均+0.053 dB（サイズ+0.03%）。18点のうち、PSNRが高いのは10点。λごとに、λ0.0006 −0.009 dB、λ0.002 +0.025 dB、λ0.008 +0.143 dB（λ0.008には、O3の崩れた点の+0.553 dBが入る）。
     - seed 1の9点の差は、−0.023〜+0.046 dB・−0.45〜+0.89%で、1点のseedの揺れ（0.13〜0.15 dB、E039）より小さい。λ0.002では、6点のうち5点で、GDのPSNRが高く、サイズは同じか小さい。
     - 曲線が平らなので（λの間で、PSNRは1.5〜2.4 dB、サイズは5〜6倍しか変わらない）、中ほどの点の+0.03 dBが、BD-rateの約2.5%にあたる。H47の得は、BD-rateでは数%だが、dBでは0.03〜0.05 dBの大きさである。
     - シーンを1つずつ外しても、GD vs O3（2 seed）はPSNR −2.13%（counterを外す）、−4.94%（kitchen）、−4.24%（bonsai）で、基準の−1%を満たす。
     - 得の出どころのstream（18点の平均、O3のファイルに対する%）：latent −0.67、offset +0.24、Gaussのスケール +0.23、anchorの座標 +0.12、確率モデル +0.08（幾何の写像Pの分）、特徴 +0.05。サイズはほぼ同じで、得はPSNRの側に出る。
  5. 得の強さ（11-29 16:4x、判定のあとで足した記述。判定は変えない）：
     - BD-PSNR（同じサイズでのPSNRの差の平均、2 seedの平均曲線）：GD vs O3 +0.050 dB（seed 0 +0.078、seed 1 +0.022）、GM vs O3 +0.024、GD vs GM +0.026。O3どうし（seed 1 vs seed 0）が+0.032 dBで、GDの得は、O3のseedだけの差と同じくらいの大きさである。
     - 18点の対応のある比べ（同じシーン・λ・seed。サイズの差を、O3の曲線の局所の傾きでPSNRに換算して引いた差）：GD vs O3 +0.052 ± 0.032 dB（t = 1.64、18点のうち10点が正）。O3の崩れた点（counter λ0.008 seed 0）を除くと**+0.022 ± 0.012 dB**（t = 1.85、17点のうち9点が正）。GM vs O3は+0.042 ± 0.036（除くと+0.010 ± 0.017）、GD vs GMは+0.010 ± 0.011。同じseedの点どうし（シーンをまたいで初期値がそろう）、同じシーンの点どうし（Scaffold-GSの段が同じ）は独立でないので、tは強さを大きめに見せる。
     - 比べのため：PD vs O3は−0.088 ± 0.045 dB（除くと−0.125 ± 0.028、t = −4.43）、P vs O3は−0.051 ± 0.041（除くと−0.078 ± 0.033）。共有の確率モデルの損は、はっきり出ている。
     - 読み：H47は事前の規則どおり成立と記録する。ただ、GDのO3に対する得の半分以上は、O3の崩れた1点から来る。残りは+0.02 dBほどで、2 seedでは、seedの揺れからはっきりとは分けられない。
     - 事前の基準（PSNRのBD-rate ≤ −1%）は、この平らな曲線では約0.012 dBにあたり、seedの揺れ（1点で0.1〜0.2 dB）より小さかった。これからの事前登録では、BD-PSNRと、この対応のある比べ（平均 ± SE）を記述に入れ、seedの揺れを踏まえた基準を足す（[研究ログ](../research_log/2026-11-29_geo_context_verdict.md)）。
- 学習の最後の崩れ（記述。11-29に見つけた）：
  - ふつうは、最後の5,000回（25,000回から30,000回）で、テストのPSNRが上がる。18本の平均で、O3 +0.157、GD +0.210、GM +0.179、PD +0.178、P +0.175 dB（ODはseed 0の9本で+0.191 dB）。
  - 109本のうち2本だけが下がった：O3のcounter λ0.008 seed 0（−0.400 dB）と、Gのcounter λ0.002 seed 0（−1.664 dB）。ほかのrunの最小は−0.034 dB。
  - 2本とも、29,500回から30,000回の間に崩れた（学習の記録は500回ごと）。
    - O3の方は、30,000回の勾配のノルムが0.0262で、いつもの0.002〜0.005の約10倍だった。
    - Gの方は、勾配のノルムは小さいままで、特徴とGaussのスケールの量子化のスケール（coding scale）が下がった（2.67 → 2.49、10.49 → 8.58）。
  - COSAは、30,000回目の状態をそのまま符号化する。崩れの原因は調べていない。
  - 11-29 21:2xの追記（記述。判定は変えない）：coding scaleの急な落ち（1回の記録で、logが0.15以上下がる）は、codec30kの378本のうち30本で、学習の途中に起きていて、多くは戻る。最後の記録で起きたのは、Gのこのrunだけだった。Gの崩れは、途中の乱れが最後の500回に当たったものと見える。詳しくは[研究ログ](../research_log/2026-11-29_geo_context_verdict.md)の「学習の終わり方」（[`gsclab.analysis.late_training`](../../src/gsclab/analysis/late_training.py)）。
- 次（判定の外。§7に候補として足す）：
  - H47-G（Gの18本）は、そのまま回し切る。事前の規則どおり、Gのcounter λ0.002 seed 0（崩れた点）も除外しない。
  - 共有の幾何の符号器の線を伸ばす：(i) 辞書が潰れない形（[E049](E049_geo_dict_norm.md)のGDN、キューにある）、(ii) 学ぶ段の数と、学ぶ段どうしの揺れ（GD6とGM6の違いの大きさ）、(iii) 記述子を物理量のstreamにも使う（§7の候補2）、(iv) E041の共有の確率モデルとの合流（§7の候補1）。

## 結論（H47-G、2026-12-01 23:57）

- **H47-G：不成立**（事前の規則のまま）。G vs O3の2 seedの平均曲線で、PSNRのBD-rate +16.39%、SSIM +14.62%、LPIPS +8.61%（基準：PSNR ≤ −1%、SSIM・LPIPS ≤ 0）。
  - seed 0は+35.24%・+29.33%・+18.60%、seed 1は−4.35%・−2.98%・−2.60%。seed 1だけなら基準を満たす。
  - シーンごと（2 seed、PSNR）：counter +75.58%、kitchen −5.38%、bonsai −0.24%。
  - 事前の規則どおり、外れ値を除かない。判定を決めたのは、counter λ0.002 seed 0の崩れた点である（最後の5,000回でPSNR −1.66 dB、量子化のスケールの落ち−0.42）。
- dBでの大きさ（記述。E051からの記述の形）：
  - BD-PSNR（2 seed）−0.154 dB。
  - 18点の対応のある比べ（同じサイズでの差）：−0.046 ± 0.101 dB（18点のうち10点が正、1点を抜いた平均の最小−0.083）。雑音を踏まえた条件（平均 > 2 SE、1点を抜いても正）は満たさない。
  - 崩れた点を除くと、+0.049 ± 0.036 dB（17点のうち10点が正。判定には使わない）。
- 記述（判定に使わない）：
  - G vs GM（シーンごとに学んで送る符号器と、他のシーンで学んで共有し送らない符号器）：2 seedのBD-rate +17.44% / +17.88% / +11.60%。対応のある比べ−0.089 ± 0.097 dB。崩れた点を除くと**+0.008 ± 0.013 dB**（17点）。
  - G vs GD：崩れた点を除くと−0.002 ± 0.009 dB（17点）。
  - streamごとのバイト（18点の平均、O3のファイルに対する%）：特徴 −0.56、latent −0.19、位置のスケール −0.08、確率モデル +0.27（Gが送る符号器の5,360 B）、offset +0.14、anchorの座標 +0.12、Gaussのスケール +0.08。合計 −0.19。
  - latentの潰れたチャネル（1〜2個）は、Gの18本のうち9本にあった。
- 読み（判定に使わない）：
  1. 崩れた点を除けば、G・GM・GDは±0.01 dBの中で同じである。幾何の符号器をシーンごとに学んで送っても、DL3DVの6シーンで学んだものを共有しても、同じサイズでの質は変わらない。共有する形は、送るバイト（5,360 B → 1,584 B）の分だけ得で、他のシーンで学んだ符号器が開発用のシーンにそのまま移ることを示す。テーマの「共通の空間への写像」が働いている証拠の1つと読む。
  2. counter λ0.002 seed 0の崩れは、幾何の文脈を持つGと[E049](E049_geo_dict_norm.md)のGDNの両方で起きた。同じ点のGM・GD・O3は崩れていない。seed 1では、どちらも崩れなかった。崩れはseedと点に依存し、幾何の文脈の学ぶ部分が多い系で起きやすい可能性がある（2例なので、言い切らない）。
  3. この崩れも含めて、学習の終わりの揺れは、[E052](E052_end_of_training.md)（学習率を下げきる終わり方）で扱っている。
- 次：H47-Gに事前の分岐はない。テーマは、E049（GDN。18本が揃うのは12-02 03:30ごろ）、E052（12-02の朝）、E051（学ぶ段のseed）の判定へ進む。研究ログ：[2026-12-01_h47g_verdict](../research_log/2026-12-01_h47g_verdict.md)。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.geo_context` が自動生成。開発用の3シーン × 3レート × 2 seed）

BD-rate（runの数：O3 seed 0：9/9、O3 seed 1：9/9、G seed 0：9/9、G seed 1：9/9、GM seed 0：9/9、GM seed 1：9/9、GD seed 0：9/9、GD seed 1：9/9）：

| 比較 | seed 0：PSNR / SSIM / LPIPS | seed 1 | 2 seedの平均曲線 | 判定 |
|---|---|---|---|---|
| H47：GD vs O3（PSNR BD ≤ -1%、SSIM・LPIPS ≤ 0） | -4.58% / -4.85% / -4.03% | -2.49% / -1.71% / -1.91% | -3.73% / -3.28% / -3.03% | **成立** |
| H47-D：GD vs GM（PSNR BD ≤ -0.5%、SSIM・LPIPS ≤ 0） | -3.58% / -1.13% / -0.64% | -2.18% / -0.15% / -0.14% | -2.86% / -0.64% / -0.38% | **成立** |
| H47-G：G vs O3（PSNR BD ≤ -1%、SSIM・LPIPS ≤ 0） | +35.24% / +29.33% / +18.60% | -4.35% / -2.98% / -2.60% | +16.39% / +14.62% / +8.61% | **不成立** |
| 記述（共有して送らない符号器 vs シーンごとの符号器）：GM vs G | -27.11% / -25.85% / -18.65% | +4.26% / +1.48% / +0.84% | -14.85% / -15.17% / -10.39% |  |
| 記述（共有の符号器 vs O3）：GM vs O3 | -1.07% / -3.80% / -3.42% | -0.31% / -1.56% / -1.78% | -0.89% / -2.67% / -2.66% |  |

シーンごとのBD-rate（2 seedの平均曲線、記述。PSNR / SSIM / LPIPS）：

| 比較 | counter | kitchen | bonsai |
|---|---|---|---|
| GD vs O3 | -7.95% / -5.60% / -5.80% | -1.27% / -2.60% / -2.32% | -2.71% / -1.45% / -0.49% |
| GD vs GM | -1.93% / +0.00% / +0.23% | +0.03% / -0.61% / -0.95% | -5.82% / -1.27% / -0.70% |
| G vs O3 | +75.58% / +35.83% / +21.86% | -5.38% / -3.25% / -2.63% | -0.24% / -0.28% / -0.06% |
| GM vs G | -46.95% / -30.60% / -22.93% | +4.27% / +1.28% / +1.26% | +3.47% / +0.11% / +0.27% |
| GM vs O3 | -6.07% / -5.59% / -6.01% | -1.28% / -2.01% / -1.40% | +3.19% / -0.18% / +0.21% |

共有の部品を学ぶ段（DL3DVの6シーン。各シーンは、共有の部品を送らずに符号化した。記述）：

| 学習 | シーン | λ | PSNR / SSIM / LPIPS | MB | 辞書：実質の項目 / 最上位の割合 / 項のRMS比 |
|---|---|---|---|---|---|
| GM6 | 074b6597 | 0.0006 | 37.693 / 0.9780 / 0.0802 | 2.040 | — |
| GM6 | 43975fac | 0.002 | 31.926 / 0.8888 / 0.1823 | 1.483 | — |
| GM6 | 6fbb0354 | 0.008 | 30.811 / 0.8892 / 0.1790 | 1.026 | — |
| GM6 | 9689fea8 | 0.0006 | 31.426 / 0.9490 / 0.1646 | 2.130 | — |
| GM6 | a9b62a77 | 0.002 | 30.618 / 0.9386 / 0.1122 | 3.047 | — |
| GM6 | bc292846 | 0.008 | 31.458 / 0.9293 / 0.1874 | 0.751 | — |
| GD6 | 074b6597 | 0.0006 | 37.627 / 0.9780 / 0.0802 | 2.035 | 1.0 / 1.00 / 1.02 |
| GD6 | 43975fac | 0.002 | 31.943 / 0.8892 / 0.1817 | 1.487 | 1.0 / 1.00 / 0.88 |
| GD6 | 6fbb0354 | 0.008 | 30.834 / 0.8891 / 0.1788 | 1.026 | 1.0 / 1.00 / 1.04 |
| GD6 | 9689fea8 | 0.0006 | 31.554 / 0.9492 / 0.1645 | 2.115 | 1.0 / 1.00 / 0.98 |
| GD6 | a9b62a77 | 0.002 | 30.632 / 0.9386 / 0.1121 | 3.049 | 1.0 / 1.00 / 1.01 |
| GD6 | bc292846 | 0.008 | 31.395 / 0.9297 / 0.1867 | 0.755 | 1.0 / 1.00 / 0.97 |

- シーンをまたいだ辞書の使われ方（記述）：6シーンを合わせた実質の項目は1.0（各シーンの平均1.0、128項目のうち）。シーンの組ごとの注意の重なり（Bhattacharyya係数、1で同じ使い方）は平均1.00（1.00〜1.00）。項目を使うシーンの数ごとの項目数（一様の重みの1/4を超える項目）：6シーン 1・5シーン 0・4シーン 0・3シーン 0・2シーン 0・1シーン 0・0シーン 127。各シーンを残りの5シーンと比べると（開発用のrunの列と同じ量）、重なり1.00〜1.00、共通の項目（残りの半分以上が使う項目）への重み1.00〜1.00。（GD6）

同じ点の比べ（seed 0）：

| シーン | λ | O3：PSNR / MB | G | GM | GD | サイズ GD/O3 − 1 | ΔPSNR GD − O3 | streamの差 GD − O3（特徴 / offset / Gaussのスケール / 位置のスケール / latent / 確率モデル、KB） | W&B（O3 · G · GM · GD） |
|---|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 29.834 / 5.580 | 29.848 / 5.565 | 29.857 / 5.561 | 29.859 / 5.584 | +0.08% | +0.025 | +14.8 / +10.9 / +12.7 / -3.4 / -34.1 / +1.6 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5kk9r8fj) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/e3mqwq2d) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/vveldo1h) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/aiwa3m51) |
| counter | 0.002 | 29.412 / 3.110 | 27.732 / 3.070 | 29.463 / 3.089 | 29.471 / 3.086 | -0.77% | +0.059 | -76.0 / +3.0 / +2.5 / -2.3 / +44.8 / +1.6 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/o57xvr06) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/728rcezo) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hr566zoz) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/d0xjtbws) |
| counter | 0.008 | 27.766 / 1.092 | 28.335 / 1.093 | 28.344 / 1.085 | 28.319 / 1.090 | -0.16% | +0.553 | +5.4 / +4.9 / +6.8 / +0.6 / -22.4 / +1.6 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ip1pamse) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lbxu3meh) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qxbyig9q) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/53fqd2cl) |
| kitchen | 0.0006 | 31.788 / 5.985 | 31.756 / 5.969 | 31.765 / 5.963 | 31.761 / 5.974 | -0.18% | -0.027 | -28.6 / +17.7 / +2.9 / -6.7 / +0.6 / +1.6 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ozq9zxgo) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rr8tss7z) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gchs5scv) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4aler09h) |
| kitchen | 0.002 | 31.180 / 2.955 | 31.179 / 2.945 | 31.151 / 2.967 | 31.159 / 2.952 | -0.09% | -0.021 | -56.1 / +12.5 / +1.7 / -3.8 / +37.7 / +1.6 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fekopod8) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ye2dg3dg) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nmt7dw55) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/e9wyju7x) |
| kitchen | 0.008 | 29.370 / 0.978 | 29.487 / 0.962 | 29.497 / 0.964 | 29.455 / 0.963 | -1.60% | +0.085 | -48.7 / +1.6 / +0.3 / -3.8 / +28.2 / +1.6 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/n55rsq8x) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/btosstrg) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8g91gl1j) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wh7rgu8a) |
| bonsai | 0.0006 | 33.015 / 4.875 | 33.057 / 4.854 | 32.941 / 4.852 | 32.994 / 4.864 | -0.22% | -0.021 | -86.6 / +15.5 / +8.2 / -0.4 / +45.5 / +1.6 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rada4c2u) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q9gpd6ct) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ddv8frs1) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lw9hzp86) |
| bonsai | 0.002 | 32.349 / 2.509 | 32.304 / 2.513 | 32.240 / 2.515 | 32.373 / 2.510 | +0.04% | +0.024 | -51.7 / +11.7 / +0.5 / -1.6 / +36.5 / +1.6 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0b8578uc) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sxexwls0) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gpbjzol8) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4n7o0hmi) |
| bonsai | 0.008 | 30.413 / 0.950 | 30.598 / 0.965 | 30.580 / 0.962 | 30.599 / 0.967 | +1.77% | +0.187 | +18.4 / +1.2 / +3.8 / +2.7 / -15.7 / +1.6 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/de69qkl4) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4t293z29) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/oc7qv1om) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mgm0cf3d) |

同じ点の比べ（seed 1）：

| シーン | λ | O3：PSNR / MB | G | GM | GD | サイズ GD/O3 − 1 | ΔPSNR GD − O3 | streamの差 GD − O3（特徴 / offset / Gaussのスケール / 位置のスケール / latent / 確率モデル、KB） | W&B（O3 · G · GM · GD） |
|---|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 29.859 / 5.577 | 29.810 / 5.535 | 29.930 / 5.558 | 29.856 / 5.559 | -0.33% | -0.003 | +17.8 / -0.0 / +0.5 / -8.0 / -30.6 / +1.6 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zmhc8ibr) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7vqdvdu5) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8kojygm1) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pa5i6puj) |
| counter | 0.002 | 29.484 / 3.081 | 29.500 / 3.075 | 29.483 / 3.086 | 29.508 / 3.075 | -0.21% | +0.024 | +20.8 / +3.5 / -5.5 / -4.8 / -22.9 / +1.6 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9p2cpjbf) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/e5m42bws) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/t57e7uz9) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nv79mjh1) |
| counter | 0.008 | 28.362 / 1.076 | 28.344 / 1.087 | 28.377 / 1.086 | 28.354 / 1.086 | +0.89% | -0.008 | +23.3 / +2.2 / +12.2 / +4.8 / -35.9 / +1.6 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/k3ood818) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/e46odctf) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1ma5kecq) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6g8de8ww) |
| kitchen | 0.0006 | 31.647 / 5.993 | 31.545 / 5.944 | 31.643 / 5.987 | 31.624 / 5.997 | +0.07% | -0.023 | +40.5 / +12.7 / +9.6 / -5.5 / -56.3 / +1.6 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/xh4ciwr2) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/iz12lmss) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/u3tfxdqe) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8ti774co) |
| kitchen | 0.002 | 31.029 / 2.955 | 31.103 / 2.933 | 31.065 / 2.947 | 31.049 / 2.942 | -0.45% | +0.020 | +23.8 / +6.6 / +10.5 / -2.4 / -53.0 / +1.6 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/d5owbqwk) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/x2kagj9e) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/p6e5nma0) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/b0qz2n4f) |
| kitchen | 0.008 | 29.420 / 0.958 | 29.471 / 0.965 | 29.437 / 0.963 | 29.462 / 0.965 | +0.73% | +0.043 | +17.9 / +2.4 / +4.6 / +1.0 / -22.1 / +1.6 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wtrsg57g) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/n9do849o) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fxsapsj5) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/xz59xf6a) |
| bonsai | 0.0006 | 33.034 / 4.873 | 32.996 / 4.856 | 33.002 / 4.909 | 33.030 / 4.896 | +0.46% | -0.005 | +93.6 / +2.8 / +0.7 / -3.7 / -73.6 / +1.6 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1fq1enoc) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/vaiw5kop) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4ojc1r8a) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/oi8g5aie) |
| bonsai | 0.002 | 32.303 / 2.512 | 32.337 / 2.509 | 32.288 / 2.508 | 32.349 / 2.511 | -0.06% | +0.046 | +62.5 / +5.3 / +3.5 / -0.2 / -76.1 / +1.6 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7d88zof5) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/03ago5ts) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/uzzj0o6g) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2sgxohwy) |
| bonsai | 0.008 | 30.539 / 0.958 | 30.540 / 0.960 | 30.507 / 0.962 | 30.538 / 0.964 | +0.65% | -0.000 | +8.5 / +4.7 / +2.9 / +0.7 / -14.6 / +1.6 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/uyi66bx5) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/r7r9oeb4) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rq76uv0p) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/o1309nw8) |

latentのチャネルと辞書の使われ方（記述。潰れたチャネル：1 KB未満。学ぶ段の6シーンとの重なり：その平均の注意とのBhattacharyya係数。共通の項目：6シーンのうち3シーン以上が使う項目）：

| シーン | λ | seed | 潰れたch O3 / G / GM / GD | GDのlatent（KB、ch 0〜3） | GDの辞書：実質の項目 / 最上位の割合 / 項のRMS比 | GD6の6シーンとの重なり / 共通の項目への重み |
|---|---|---|---|---|---|---|
| counter | 0.0006 | 0 | 1 / 0 / 2 / 2 | 56.8 · 60.8 · 0.04 · 0.04 | 1.0 / 1.00 / 0.94 | 1.00 / 1.00 |
| counter | 0.0006 | 1 | 0 / 0 / 1 / 0 | 62.4 · 43.9 · 37.1 · 44.8 | 1.0 / 1.00 / 0.94 | 1.00 / 1.00 |
| counter | 0.002 | 0 | 2 / 0 / 2 / 1 | 52.0 · 60.1 · 23.7 · 0.04 | 1.0 / 1.00 / 0.94 | 1.00 / 1.00 |
| counter | 0.002 | 1 | 0 / 0 / 1 / 1 | 57.1 · 0.04 · 42.2 · 43.2 | 1.0 / 1.00 / 0.94 | 1.00 / 1.00 |
| counter | 0.008 | 0 | 0 / 2 / 2 / 2 | 27.4 · 30.7 · 0.04 · 0.04 | 1.0 / 1.00 / 0.99 | 1.00 / 1.00 |
| counter | 0.008 | 1 | 0 / 2 / 2 / 2 | 30.0 · 0.04 · 0.04 · 25.7 | 1.0 / 1.00 / 0.99 | 1.00 / 1.00 |
| kitchen | 0.0006 | 0 | 1 / 1 / 2 / 1 | 72.4 · 64.8 · 37.6 · 0.04 | 1.0 / 1.00 / 0.89 | 1.00 / 1.00 |
| kitchen | 0.0006 | 1 | 0 / 0 / 1 / 1 | 76.8 · 0.04 · 48.9 · 48.4 | 1.0 / 1.00 / 0.89 | 1.00 / 1.00 |
| kitchen | 0.002 | 0 | 2 / 2 / 2 / 1 | 65.7 · 62.8 · 37.4 · 0.04 | 1.0 / 1.00 / 0.87 | 1.00 / 1.00 |
| kitchen | 0.002 | 1 | 0 / 0 / 1 / 1 | 68.2 · 0.04 · 45.7 · 47.8 | 1.0 / 1.00 / 0.87 | 1.00 / 1.00 |
| kitchen | 0.008 | 0 | 3 / 2 / 1 / 2 | 36.1 · 28.1 · 0.04 · 0.04 | 1.0 / 1.00 / 0.82 | 1.00 / 1.00 |
| kitchen | 0.008 | 1 | 0 / 1 / 2 / 2 | 38.5 · 0.04 · 0.04 · 27.1 | 1.0 / 1.00 / 0.82 | 1.00 / 1.00 |
| bonsai | 0.0006 | 0 | 2 / 1 / 1 / 2 | 102.1 · 107.4 · 0.04 · 0.04 | 1.0 / 1.00 / 0.85 | 1.00 / 1.00 |
| bonsai | 0.0006 | 1 | 0 / 0 / 1 / 1 | 112.0 · 81.3 · 0.04 · 92.6 | 1.0 / 1.00 / 0.85 | 1.00 / 1.00 |
| bonsai | 0.002 | 0 | 2 / 1 / 1 / 2 | 67.0 · 72.8 · 0.39 · 0.04 | 1.0 / 1.00 / 0.94 | 1.00 / 1.00 |
| bonsai | 0.002 | 1 | 0 / 0 / 2 / 2 | 74.2 · 0.04 · 0.04 · 63.6 | 1.0 / 1.00 / 0.94 | 1.00 / 1.00 |
| bonsai | 0.008 | 0 | 0 / 0 / 2 / 2 | 38.2 · 0.04 · 27.1 · 0.04 | 1.0 / 1.00 / 0.91 | 1.00 / 1.00 |
| bonsai | 0.008 | 1 | 0 / 1 / 2 / 2 | 35.6 · 0.04 · 0.04 · 25.1 | 1.0 / 1.00 / 0.92 | 1.00 / 1.00 |

<!-- results:end -->
