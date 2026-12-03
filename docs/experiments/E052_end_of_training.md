# E052：学習の終わりの揺れ — 最後に学習率を下げると、1点の揺れが減るか（O3の18本から2,500回続ける）

- 作成：2026-11-29 21:33（目的・仮説・判定基準は結果を見る前に固定） / 状態：完了（2026-12-03、H52-N・H52-Gとも成立）
- 位置付け：
  - [RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §7の候補10（学習の終わりの揺れを減らす）。
  - 新テーマの比べでは、1点の揺れが、測りたい差より大きい。
    - 同じ系のseed 1 vs seed 0の、同じサイズでの差のRMSは0.086 dB（1本あたり約0.06 dB）。
    - 測りたい差は+0.02〜+0.05 dBである（[E047](E047_geo_context.md)の強さの記述：GD vs O3は、O3の崩れた1点を除くと+0.022 ± 0.012 dB）。
    - そのため、2 seedでは分けきれていない。
  - [研究ログ](../research_log/2026-11-29_geo_context_verdict.md)の「学習の終わり方」（[`late_training`](../../src/gsclab/analysis/late_training.py)）：
    - 同じ系のseed 1 vs seed 0の、同じサイズでの差は、最後の剪定（25,000回）の直後と最後（30,000回）とで、相関がない（−0.19、O3・GD・GM・PDの35点）。
    - つまり、1点の最後の差は、最後の5,000回の中でできる。
  - [E040](E040_warmstart_screen.md)：学習済みのrunを、最後の学習率のまま5,000回続けると、視点の順のseedを変えただけで、PSNRが−0.133・−0.042・−0.033 dB動いた（playroom、O0、Adamは空から）。
  - codec30kは、45kの計画の30,000回の点で終わる。そのため、学習率は下がりきらない。
    - 特徴（0.0075）・スケール（0.007）・covのMLP（0.004）の学習率は、初めから終わりまで一定である。
    - 符号化の群は5.4e-4、coding scaleは0.00215で終わる（45kの終わりは0.0004と0.001）。
  - この実験では、O3の最後の状態から、2つのやり方で同じ2,500回だけ続ける。(C) 最後の学習率のまま、(A) 学習率を1/100へ下げながら、である。
    - 視点の順だけを変えた2本の差で、終わりの揺れの大きさを測る。
    - 学習率を下げたときに、その揺れが減るか、質が上がるかを測る。
- 開発用のシーン：counter・kitchen・bonsai（§7）。出発点は、O3の18本（E023のseed 0、[E039](E039_o3_seed_reference.md)のseed 1）。

## 方法

### 続けて学ぶ手順（[`gsclab.models.warmstart`](../../src/gsclab/models/warmstart.py)に3つの設定を足す）

- 足す設定の既定は、どれもE040の動きのまま。E040のrunは、同じ設定で同じ動きになる。
- 出発点：O3のrunの`checkpoints/final.pt`（30,000回。offsetのmaskは25,000回で確定している）。
- 同じ系（O3、[`gsclab.models.cosa_orbit`](../../src/gsclab/models/cosa_orbit.py)、回転＋チャネル別ステップ）で読み込む。足すパラメータはない。
- 新しい設定：
  - `warm.optimizer=keep`：出発点のAdamの状態（1次と2次のmoment）も読み込む。COSAの`train.resume`と同じ。既定は`fresh`（E040：空から）。
  - `warm.anneal=r`：どの群の学習率にも、最後の値に r^((t − t₀)/K) を掛ける（tは回数、t₀は出発点の回数）。K回目で、最後の値のr倍になる。既定はr = 1。
  - `warm.eval_interval=n`：n回ごとに、テスト視点で評価する（実bitstreamに符号化し、復号して評価する。最後の評価は別に行う）。既定は0（E040：途中の評価なし）。
- そのほかは、E040の手順Wと同じ。
  - 学習率は、通常の30,000回の予定の終わりの値。Aは、それに上の係数を掛ける。
  - レートの重みはλのまま。maskは出発点のまま（刈り込みなし）。
  - 終わったら、通常のrunと同じく、実bitstreamに符号化し、復号して、テスト視点で評価する。
- K = 2,500（30,001〜32,500回）。

### 系（出発点ごとに4つ）

| 系 | 学習率 | 視点の順のseed（`train.seed`） | 途中の評価 |
|---|---|---|---|
| C | 最後の値のまま（r = 1） | 出発点と同じ（0か1） | 250回ごと |
| A | 最後の値 × 0.01^((t − 30,000)/2,500)（32,500回で1/100） | 出発点と同じ | 250回ごと |
| C′ | Cと同じ | 出発点 + 10（10か11） | なし |
| A′ | Aと同じ | 出発点 + 10 | なし |

- 18の出発点 × 4 = 72 run。
- CとAは、出発点・視点の順・評価の時刻が同じで、学習率だけが違う。
- C′ − Cと、A′ − Aは、同じ出発点から、視点の順だけが違う2本の差である。これで、終わりの揺れを測る。
  - `train.seed`は、続けの始めに乱数を初期化する。視点の順と、学習中の量子化の雑音が変わる。
  - GPUの非決定性（rasterizerの逆伝播のatomicな足し算）があるので、同じ設定でもbit単位では一致しない。この揺れも、終わりの揺れに入る。
- 結果を見る前に決めたこと（調整しない）：K、r、seedの足し方、評価の間隔。

### 同じサイズでの差

- 同じ出発点の2本の差：d = ΔPSNR − k · ln(サイズの比)。
  - kは、出発点のseedのO3の曲線（30,000回）の、その点での局所の傾き（[`two_seeds.slopes`](../../src/gsclab/analysis/two_seeds.py)：両端は隣の区間の傾き、真ん中は両側の平均）。
- 1本の中の揺れ（記述）：CとAの10回の評価（30,250〜32,500回）のPSNRを、32,500回のサイズにそろえる（同じk）。時刻についての直線を引き、その残りの標準偏差をとる。

## 判定基準（事前固定）

- 指標：実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS（E047と同じ）。
- **H52-N**（下げると、終わりの揺れが減る）：A′ − Aの同じサイズでの差の、18の出発点でのRMSが、C′ − CのRMSの0.5倍以下。
- **H52-G**（下げると、良くなる）：A vs Cの18点の対応のある比べで、平均 > 2 SE、かつdrop-oneの最小値 > 0（seedの揺れを踏まえた規則、E051と同じ形）。
- 判定は、72 runが揃った時点で行う。外れ値は除外しない。O3の崩れた点（counter λ0.008 seed 0）も含める。

判定：

- H52-Nが成立 → 「学習率を下げて続ける段（A）で、終わりの揺れが半分以下になる」と記録する。次の2つを、それぞれ事前登録する。
  - (i) 新テーマの各系の18本にAを足して、判定の外の記述として読み直す。これまでの判定は、30,000回の結果のまま変えない。
  - (ii) これからの事前登録の学習の手順に、最後に学習率を下げる段を入れるかを、O3から比べ直して決める。
- H52-Nが不成立で、H52-Gが成立 → 「下げると良くなるが、揺れは減らない」と記録する。良くなる分を、学習の手順の候補として残す（同じく事前登録して比べ直す）。
- どちらも不成立 → 「学習率を下げても、揺れも質も変わらない」と記録する。
  - Cの1本の中の揺れが大きければ（残りの標準偏差の、18本の中央値 ≥ 0.03 dB）、パラメータの移動平均（EMA）を次の形として事前登録する。
  - 小さければ、候補10を閉じる。終わりの揺れは、1本の中の揺らぎではなく、どの状態に落ちるかで決まる、と記録する。

記述（判定に使わない）：

- A vs C、C vs 出発点、A vs 出発点：BD-rate（PSNR・SSIM・LPIPS、2 seedの平均曲線、PCHIP）、BD-PSNR、18点の対応のある比べ。
- 終わりの揺れの大きさ（C′ − C、A′ − AのRMS）。同じ系のseed 1 vs seed 0の差のRMS（出発点：O3の崩れた点を除いて0.095 dB）と並べる。
- 同じ系のseed 1 vs seed 0の、同じサイズでの差のRMS：出発点、C、A、C′、A′。
- CとAの途中の評価の流れと、1本の中の揺れ（残りの標準偏差）。
- 崩れた出発点（O3のcounter λ0.008 seed 0）は、続けると戻るか。
- streamごとのバイト。学習の記録（coding scale、損失）。

## 実行

- 試運転（判定に使わない）：`scripts/train/trial_E052.sh`。
  - O3を、解像度1/4・600回で学ぶ（最後の剪定を300回にして、剪定の後の状態を作る）。これを出発点にする。
  - K = 0・`warm.optimizer=keep`の続けが、出発点の`scene.bin`をbit単位で再現すること。
  - K = 100のCとA（r = 0.01、`warm.eval_interval=50`、記録は50回ごと）：
    - 最後の記録で、Aの学習率がCの0.01倍であること。
    - 途中の評価が1回入ること。
    - 台帳（成分の合計が`scene.bin`の実バイトと一致）と`decode_check`が通ること。
  - 最大のGPUメモリを記録する。
- キュー：tmux `e052`、`scripts/train/queue_E052.sh`。試運転 → 72 run → 解析。
  - runの順：出発点はλ0.002・0.008・0.0006 × counter・kitchen・bonsai × seed 0・1。各出発点で、C・A・C′・A′の順。
  - GPUの取り分は、O3のrunと同じ（counter 7.8、kitchen 9.0、bonsai 9.6 GB）。止まったら、1.5 GB足してもう一度回す。
  - GPUの順番（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)）：E049の後、E037の前。理由：1本が短い（約15〜25分）。また、Aが揺れを減らすなら、E037・E043のpart c・E051の比べを、判定の外で読み直すのに使える。
- 解析：`python -m gsclab.analysis.end_of_training`（下の結果の表を自動で書く）。

## 経過（判定に使わない）

- 21:33、事前登録をコミットした。21:3x、実装と試運転のスクリプトを書いた。
  - [`warmstart`](../../src/gsclab/models/warmstart.py)に`warm.optimizer`・`warm.anneal`・`warm.eval_interval`を足した。既定はE040の動きのまま。
  - 解析は[`end_of_training`](../../src/gsclab/analysis/end_of_training.py)。
  - スクリプトは[`trial_E052.sh`](../../scripts/train/trial_E052.sh)と[`queue_E052.sh`](../../scripts/train/queue_E052.sh)。
  - テストを1つ足した（出発点のAdamの状態をそのまま読み込むこと、どの群の学習率もK/2で0.1倍・Kで0.01倍になりその後は保つこと、新しいパラメータのある系ではAdamを読み込まないこと）。
- 21:37、手でgpuroomを確かめた（1.5 GB）。同じコマンドにこの実験のキューのスクリプトの名前があったため、gpuroomは、これをe052の求めとして記録した。
  - e052のキューはまだ動いていない。gpuroomは、走っているキューの取り分しか数えない（後でキューを始めても、その前の記録は数えない）。そのため、ほかのキューへの影響はない。
- 21:40〜21:45、テストを回した（113本すべて通った。新しい1本を含む）。
- 21:46〜21:58、試運転を手で回した（4.5 GB、gpuroomでは短いprobe）。通った。
  - 出発点：O3、counter、解像度1/4、600回、最後の剪定は300回。10,533,203 B。最大のGPUメモリは3.69 GiB（確保は4.44 GiB）。
  - C0（K = 0、Adamを読み込む）：出発点の`scene.bin`をbit単位で再現した。
  - C100とA100（K = 100、50回ごとに評価）：
    - Aの学習率は、Cに対して650回目で0.10000倍、700回目で0.01000倍だった（符号化の群とlatentの群）。
    - 途中の評価は650回目の1回だった。
    - 最大のGPUメモリは3.61 GiB（確保は3.96〜3.97 GiB）。
  - 出発点・C100・A100で、台帳（成分の合計が`scene.bin`の実バイトと一致）と`decode_check`（全streamで半ステップ以内、maskは一致）が通った。
- 22:00、キューを始めた（tmux `e052`）。
  - 21:59の1回目は、スクリプトに実行の権限がなく、すぐに止まった。権限を付けて（コミット a232096）、入れ直した。
  - e052は、最初のrun（C、counter λ0.002、出発点のseed 0）のために7.8 GBを求めて待っている。GとE049が16.6 GBを持っていて、予算は21.5 GB。どちらかのキューが終わってから入る。
- 12-01 00:46、最初の出発点（counter λ0.002 seed 0）の4本を記録した（この間、この作業のセッションが切れていて、記録していなかった。記述。判定は72本が揃ってから）。
  - 4本は、11-30 01:27、12:46、18:34、21:04に、E049のキューがrunの間に回すprobe（1.5 GB）のあいだの空きに入った。1本は約11分。
    - gpuroomの規則では、probeのあいだのE049の取り分はprobeの1.5 GBになる。なので、順番が後ろのE052が入れる（E047の経過に書いた「同じ穴」）。
    - E049の次のrunは、そのたびに8〜13分待った（計約33分）。GPUの上限（21.5 GB）は超えていない。
  - 結果（PSNR / MB。W&B：C [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rl8ki6ec)、A [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2v9e0dn8)、C′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/quqhq1lw)、A′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/a6ueide7)）：
    - 出発点（O3）29.412 / 3.110、C 29.396 / 3.125、A 29.806 / 3.161、C′ 29.352 / 3.116、A′ 29.796 / 3.159。どれも台帳と`decode_check`が通った。
    - 同じサイズでの差：A − C +0.397 dB、C′ − C −0.041 dB、A′ − A −0.009 dB。
  - 評価の推移（250回ごと）：
    - Cは、29.29〜29.47 dBのあいだを上下し、向きはない（直線を引いた残りのSD 0.058 dB）。
    - Aは、30,250回の29.57から31,750回の29.81まで単調に上がり、その後は29.80〜29.81にとどまる。
    - SSIM（0.9015 → 0.9062）とLPIPS（0.2189 → 0.2142）も、Aでだけ良くなった。
  - 読むときの注意：1つの出発点だけである。H52-NとH52-Gは、事前登録のとおり、72本が揃ってから判定する。
- 12-01 00:47〜01:02、上の穴を[`gsclab.gpuroom`](../../src/gsclab/gpuroom.py)で塞いだ（判定基準・runの中身には関わらない）。
  - 直す前：runの間のキューは、最後に許された量（probeなら1.5 GB）だけを取り分として持っていた。予約を持つキューは、取り分を持たなかった。
  - 直した後：キューは、始まってから許された最大の量を取り分として持つ。probeの予約のように、それより小さい予約を持つ間は、差を取り分として持つ。
  - このままだと、Gのキューが終わった後、E049のprobeの間に、順番がE052より後のE037のrun（約2.5時間）が入り、E052を何度も止めるところだった。
  - テストを1つ足した（probeの間と後の取り分、前のキューは止めないこと、始め直したキューとidleのキューは取り分を持たないこと、最大の記録がない状態では最後の許可を使うこと）。114本すべて通った。1回目は、足したテストの期待値の誤り（待っているe052の取り分を数えていなかった）で1本落ちた。logは`logs/failed_runs/`に残した。
  - 直した後も、動いているキューの判定は変わっていない（GとE049は、予約と同じ量で、余分な取り分はない）。E052は、Gのキューが終わるまで、E049のprobeの間には入らない。
- 12-01 23:59、17:30〜23:55を記録した（この間、この作業のセッションが切れていて、記録していなかった。キューは止まらずに動いた。記述。判定は72本が揃ってから）。
  - E047のGのキューが17:27:58に終わり、17:30:19に、この実験がその枠に入った（kitchen λ0.002 seed 0のC）。gpuroomを直した後、Gが終わるまでの入れ替わり（5回）とE049のprobeの間は、どれも待った。
  - 17:30〜23:55に30本が終わった（1本13〜16分）。どれも台帳と`decode_check`が通った（decode_checkのOKは計34本）。W&Bのリンクは、下の自動の表の各行にある。
  - 出発点ごとの4本（C・A・C′・A′）が揃った時刻（seed 0）：kitchen λ0.002 18:25、bonsai λ0.002 19:19、counter λ0.008 20:08、kitchen λ0.008 20:53、bonsai λ0.008 21:37、counter λ0.0006 22:24、kitchen λ0.0006 23:28。bonsai λ0.0006はCとAが終わり、23:54からC′を回している。
  - seed 0の出発点9点の、同じサイズでの差（自動の表から。記述）：
    - A − C：9点すべてで正、+0.118〜+0.775 dB（平均+0.412 dB）。最も小さいのは、O3が崩れた点のcounter λ0.008（+0.118。Cでも+0.52 dB戻った）。
    - A′ − A（視点の順だけを変えた2本の差）：8点で−0.017〜+0.046 dB。
    - C′ − C：8点で−0.317〜+0.068 dB。
    - 学習率を下げた2本はほぼ同じ所に着き、下げなかった2本は大きく離れることがある。
  - 残りは38本（seed 1の出発点の36本と、bonsai λ0.0006 seed 0のC′・A′）。この速さなら、12-02の08:00〜10:00ごろに揃う。
- 12-02 00:25、seed 0の出発点9点の36本が揃った（最後のbonsai λ0.0006は00:22。C [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0f1qvvso)・A [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3benhu10)・C′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/o39i1g19)・A′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/729y4kul)。どれも台帳と`decode_check`が通った。記述）。
  - bonsai λ0.0006 seed 0：A − C +0.775 dB、C′ − C −0.170 dB、A′ − A −0.019 dB。
  - seed 0の9点で、視点の順だけが違う2本の差のRMS：Aどうし0.019 dB、Cどうし0.142 dB。
  - A − Cは、9点すべてで正（+0.118〜+0.775 dB、平均+0.412 dB）。
  - 続けて、seed 1の出発点の36本に入った。
- 12-02 01:22、seed 1の最初の出発点（counter λ0.002）の4本が揃った（01:19。C [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/j42vv0ip)・A [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/85yhp2n5)・C′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/n2tqvxmh)・A′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/v8a7jdc6)。どれも台帳と`decode_check`が通った。記述）。
  - A − C +0.257 dB、C′ − C −0.170 dB、A′ − A +0.007 dB。seed 0と同じ向きである。
  - 40本が終わり、残りは32本。
- 12-02 02:21、seed 1のkitchen λ0.002の4本が揃った（02:18。C [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2h5ofj1p)・A [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/srk8ud3b)・C′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q0n8kdpj)・A′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zut8z2oa)。どれも台帳と`decode_check`が通った。記述）。
  - A − C +0.401 dB、C′ − C −0.005 dB、A′ − A −0.027 dB。
  - 44本が終わり、残りは28本。02:18から、E037のrunが横で回る。
- 12-02 03:15、seed 1のbonsai λ0.002の4本が揃った（03:13。C [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/yxuhd9bj)・A [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lmdqqmw4)・C′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fuf62q16)・A′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7ssl0u3u)。どれも台帳と`decode_check`が通った。記述）。
  - A − C +0.622 dB、C′ − C +0.065 dB、A′ − A −0.022 dB。
  - 48本が終わり、残りは24本。
- 12-02 04:06、seed 1のcounter λ0.008の4本が揃った（04:03。C [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/e9d53oj8)・A [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ch54amer)・C′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qk4fyxwn)・A′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/bz6iu1xq)。どれも台帳と`decode_check`が通った。記述）。
  - A − C +0.210 dB、C′ − C +0.002 dB、A′ − A +0.002 dB。
  - 52本が終わり、残りは20本。
- 12-02 04:57、seed 1のkitchen λ0.008の4本が揃った（04:55。C [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/dbh0vf0z)・A [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/txf76o7x)・C′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gfgoa5qc)・A′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q332s3t8)。どれも台帳と`decode_check`が通った。記述）。
  - A − C +0.342 dB、C′ − C +0.045 dB、A′ − A −0.006 dB。
  - 56本が終わり、残りは16本。
- 12-02 05:48、seed 1のbonsai λ0.008の4本が揃った（05:47。C [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/bzacmg8m)・A [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9w6se0rt)・C′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/edtcr94r)・A′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/vsv9fzrw)。どれも台帳と`decode_check`が通った。記述）。
  - A − C +0.368 dB、C′ − C +0.024 dB、A′ − A −0.015 dB。
  - 60本が終わり、残りは12本。
- 12-02 06:46、seed 1のcounter λ0.0006の4本が揃った（06:45。C [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/e43i65o5)・A [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9zldbxyi)・C′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tx2csdpt)・A′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q60czbey)。どれも台帳と`decode_check`が通った。記述）。
  - A − C +0.347 dB、C′ − C +0.010 dB、A′ − A −0.008 dB。
  - 64本が終わり、残りは8本。
- 12-02 08:02、seed 1のkitchen λ0.0006の4本が揃った（08:00。C [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6u8tqrg9)・A [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2ro1so4n)・C′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/v4lc5flh)・A′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ncn9qgc9)。どれも台帳と`decode_check`が通った。記述）。
  - A − C +0.482 dB、C′ − C +0.004 dB、A′ − A −0.007 dB。
  - 68本が終わり、残りは4本。

- 12-02 08:52〜12-03 08:55、作業のセッションが切れて、記録していなかった。キューは止まらず、失敗したrunはない。12-03 08:59に、終わった時刻（`results.json`の時刻）を添えて書いた。
- 12-02 08:58、最後の出発点（seed 1のbonsai λ0.0006）の4本が揃った（C 08:15・A 08:32・C′ 08:46・A′ 08:58。C [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rzlavsx3)・A [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/agusetv3)・C′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kcn7ro0b)・A′ [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7s81f0ez)。どれも台帳と`decode_check`が通った。記述）。
  - A − C +0.686 dB、C′ − C −0.029 dB、A′ − A +0.024 dB。
  - 72本が揃った。キューは09:00に終わり、空いた枠には、GPUの順番どおり、E043のpart c（ODのseed 1）が09:01に入った。

## 結論（H52-N・H52-G、2026-12-03 09:00）

- **H52-N：成立**。視点の順だけが違う2本の差の、18の出発点でのRMSは、A′ − Aが0.018 dB、C′ − Cが0.110 dBで、比は0.16（基準：0.5以下）。
  - いちばん大きいC′ − C（−0.317 dB）を除いても、比は0.21（記述）。
  - 学習率を1/100まで下げながら続けると、終わりの揺れは約6分の1になる。
- **H52-G：成立**。A vs Cの18点の対応のある比べで、+0.413 ± 0.039 dB（t = 10.48、18点すべて正、drop-oneの最小+0.391 dB）。
  - 2 seedの平均曲線のBD-rateは、PSNR −24.58%、SSIM −9.36%、LPIPS −4.30%。BD-PSNRは+0.403 dB。
- 2つの判定は、自動の集計（`gsclab.analysis.end_of_training`）と、`results.json`から別に書いた計算（傾きと統計を自前で計算）とで一致した。
- 記述（判定に使わない）：
  - 得は、レートが高いほど大きい。λ0.0006で+0.529 dB、λ0.002で+0.433、λ0.008で+0.275（どのλでも6点すべて正）。
    - シーンでは、bonsai +0.561、kitchen +0.389、counter +0.288。seedでは、seed 0が+0.412、seed 1が+0.413。
  - 回数を足しただけ（C）では、O3とほとんど変わらない（+0.032 ± 0.032 dB、18点のうち10点が正）。得は、学習率を下げきることから来る。
  - Aの10回の評価で、同じサイズのPSNRは、30,250→31,250回で+0.261 dB上がり、最後の500回では+0.001 dB（−0.017〜+0.010）。2,500回で、ほぼ上がりきっている。
  - Aのファイルは、Cより平均58.7 KB大きい（特徴 +44.7 KB、offset +6.7 KB）。同じサイズでの差は、この分を差し引いた値である。
  - 同じ系のseed 1 vs seed 0の、同じサイズでの差のRMSは、Aで0.091 dB（O3の崩れた点を除くと0.068）、O3で0.225 dB（同0.095）。
    - 視点の順による揺れ（0.018）は消えるが、2つのseedの30,000回の道筋の違い（1点あたり約0.07 dB）は残る。
    - 系どうしの比べ（別々に学んだ2本）では、Aを当てても、1点の揺れは約0.07 dBと見込まれる。18点の対応のある比べのSEは約0.016 dB、2 SEは約0.03 dBになる。これまでの系どうしの差（0.02〜0.07 dB）のうち、小さい側は、18点ではまだ分けきれない。
  - 公式のCOSAとの比べ（seed 0どうし。O0のseed 1はキューにある）：A vs O0は、BD-rate −24.87% / −13.13% / −8.66%、BD-PSNR +0.428 dB、同じサイズでの差 +0.434 ± 0.054 dB（9点すべて正）。
  - 論文の数字（float、15K+30K）との比べ（Aは2 seedの平均）：BD-rate −24.18% / −2.91% / +5.89%、BD-PSNR +0.365 dB、同じサイズでの差 +0.321 ± 0.070 dB（9点のうち8点が正）。
    - PSNRでは論文を超える。LPIPSでは、まだ論文より悪い（O0は+18.85%、O3は+14.26%）。
- 事前の分岐：H52-Nが成立したので、(i)と(ii)を、それぞれ事前登録する。これまでの各実験の判定は、30,000回の結果のまま変えない。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.end_of_training` が自動生成。O3の18本から2,500回続けた72 run）

判定（runの数：C 18/18、A 18/18、C′ 18/18、A′ 18/18）：

- **H52-N**（基準：A′ − AのRMS ≤ 0.5 × C′ − CのRMS）：A′ − A 0.018 dB、C′ − C 0.110 dB、比 0.16 → **成立**
- **H52-G**（基準：A vs Cの対応のある比べで、平均 > 2 SE、かつdrop-oneの最小値 > 0）：+0.413 ± 0.039 dB（t = 10.48、正 18/18、drop-oneの最小 +0.391） → **成立**

比べ（記述。BD-rateは2 seedの平均曲線、PCHIP。対応のある比べは18点）：

| 比べ | PSNR | SSIM | LPIPS | BD-PSNR dB | 対応のある比べ | O3の崩れた点を除く |
|---|---|---|---|---|---|---|
| A vs C | -24.58% | -9.36% | -4.30% | +0.403 | +0.413 ± 0.039 dB（t = 10.48、正 18/18、drop-oneの最小 +0.391） | +0.430 ± 0.037 dB（t = 11.46、正 17/17、drop-oneの最小 +0.408） |
| C vs O3 | -2.52% | -1.77% | -1.92% | +0.032 | +0.032 ± 0.032 dB（t = 1.02、正 10/18、drop-oneの最小 +0.003） | +0.003 ± 0.012 dB（t = 0.23、正 9/17、drop-oneの最小 -0.002） |
| A vs O3 | -26.55% | -11.00% | -6.13% | +0.435 | +0.445 ± 0.032 dB（t = 13.88、正 18/18、drop-oneの最小 +0.431） | +0.433 ± 0.032 dB（t = 13.73、正 17/17、drop-oneの最小 +0.417） |
| C′ vs O3 | +1.47% | +1.03% | -0.25% | -0.014 | -0.007 ± 0.026 dB（t = -0.25、正 12/18、drop-oneの最小 -0.019） | -0.019 ± 0.024 dB（t = -0.83、正 11/17、drop-oneの最小 -0.025） |
| A′ vs O3 | -25.87% | -10.78% | -6.09% | +0.425 | +0.439 ± 0.033 dB（t = 13.28、正 18/18、drop-oneの最小 +0.424） | +0.424 ± 0.031 dB（t = 13.58、正 17/17、drop-oneの最小 +0.409） |

終わりの揺れ（同じ出発点から、視点の順だけが違う2本の差のRMS）と、seed 1 vs seed 0（同じ系、同じサイズでの差。kはseed 0のO3の曲線）のRMS：

| 系 | 視点の順だけが違う2本の差のRMS dB | seed 1 vs seed 0のRMS dB | 同（O3の崩れた点を除く） |
|---|---|---|---|
| O3 | — | 0.225 | 0.095 |
| C | 0.110 | 0.085 | 0.083 |
| A | 0.018 | 0.091 | 0.068 |
| C′ | — | 0.183 | 0.123 |
| A′ | — | 0.082 | 0.069 |

出発点ごと（PSNR / MB。差は同じサイズでの差 dB）：

| シーン | λ | seed | O3（出発点） | C | A | C′ | A′ | A − C | C′ − C | A′ − A | W&B（C · A · C′ · A′） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 0 | 29.834 / 5.580 | 29.842 / 5.567 | 30.257 / 5.709 | 29.846 / 5.588 | 30.252 / 5.711 | +0.397 | +0.002 | -0.005 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qo71mb8w) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qc4ao88h) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q9lj101t) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ln2w4esg) |
| counter | 0.002 | 0 | 29.412 / 3.110 | 29.396 / 3.125 | 29.806 / 3.161 | 29.352 / 3.116 | 29.796 / 3.159 | +0.397 | -0.041 | -0.009 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rl8ki6ec) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2v9e0dn8) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/quqhq1lw) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/a6ueide7) |
| counter | 0.008 | 0 | 27.766 / 1.092 | 28.290 / 1.087 | 28.421 / 1.096 | 28.016 / 1.117 | 28.466 / 1.095 | +0.118 | -0.317 | +0.046 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/vf5rw4qp) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/dj60sgy0) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/yf4asq84) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/r6wf21t3) |
| kitchen | 0.0006 | 0 | 31.788 / 5.985 | 31.699 / 5.999 | 32.202 / 6.121 | 31.718 / 6.039 | 32.196 / 6.123 | +0.485 | +0.014 | -0.006 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mu8i5stj) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/p5i3te2i) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q2so8ezk) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wzqt1iyb) |
| kitchen | 0.002 | 0 | 31.180 / 2.955 | 31.156 / 2.956 | 31.550 / 3.011 | 31.219 / 2.967 | 31.532 / 3.009 | +0.370 | +0.059 | -0.017 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/629p14ky) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wz1hm2me) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/enh3140u) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lkpi1p9k) |
| kitchen | 0.008 | 0 | 29.370 / 0.978 | 29.370 / 0.974 | 29.634 / 0.982 | 29.438 / 0.975 | 29.623 / 0.979 | +0.251 | +0.068 | -0.006 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/henar03s) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0cqbs4zk) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5s5h7yqc) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/d3e54ino) |
| bonsai | 0.0006 | 0 | 33.015 / 4.875 | 32.927 / 4.881 | 33.724 / 4.990 | 32.752 / 4.860 | 33.705 / 4.992 | +0.775 | -0.170 | -0.019 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0f1qvvso) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3benhu10) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/o39i1g19) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/729y4kul) |
| bonsai | 0.002 | 0 | 32.349 / 2.509 | 32.343 / 2.502 | 32.930 / 2.559 | 32.143 / 2.502 | 32.912 / 2.556 | +0.554 | -0.200 | -0.017 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7oywjtk5) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/91yk517a) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/dfn1q9t7) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6b8miqkn) |
| bonsai | 0.008 | 0 | 30.413 / 0.950 | 30.481 / 0.951 | 30.868 / 0.962 | 30.423 / 0.950 | 30.857 / 0.963 | +0.363 | -0.056 | -0.013 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/phfavhxj) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/frdrsrpo) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1cgomczu) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/i4c58fhx) |
| counter | 0.0006 | 1 | 29.859 / 5.577 | 29.897 / 5.596 | 30.258 / 5.720 | 29.905 / 5.581 | 30.250 / 5.721 | +0.347 | +0.010 | -0.008 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/e43i65o5) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9zldbxyi) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tx2csdpt) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q60czbey) |
| counter | 0.002 | 1 | 29.484 / 3.081 | 29.564 / 3.086 | 29.836 / 3.143 | 29.393 / 3.080 | 29.843 / 3.142 | +0.257 | -0.170 | +0.007 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/j42vv0ip) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/85yhp2n5) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/n2tqvxmh) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/v8a7jdc6) |
| counter | 0.008 | 1 | 28.362 / 1.076 | 28.388 / 1.082 | 28.608 / 1.092 | 28.387 / 1.079 | 28.610 / 1.092 | +0.210 | +0.002 | +0.002 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/e9d53oj8) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ch54amer) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qk4fyxwn) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/bz6iu1xq) |
| kitchen | 0.0006 | 1 | 31.647 / 5.993 | 31.709 / 6.004 | 32.209 / 6.127 | 31.714 / 6.013 | 32.202 / 6.131 | +0.482 | +0.004 | -0.007 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6u8tqrg9) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2ro1so4n) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/v4lc5flh) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ncn9qgc9) |
| kitchen | 0.002 | 1 | 31.029 / 2.955 | 31.090 / 2.956 | 31.507 / 2.997 | 31.082 / 2.946 | 31.484 / 3.008 | +0.401 | -0.005 | -0.027 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2h5ofj1p) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/srk8ud3b) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q0n8kdpj) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zut8z2oa) |
| kitchen | 0.008 | 1 | 29.420 / 0.958 | 29.437 / 0.962 | 29.791 / 0.970 | 29.480 / 0.961 | 29.787 / 0.971 | +0.342 | +0.045 | -0.006 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/dbh0vf0z) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/txf76o7x) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gfgoa5qc) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q332s3t8) |
| bonsai | 0.0006 | 1 | 33.034 / 4.873 | 32.973 / 4.865 | 33.682 / 4.964 | 32.944 / 4.866 | 33.705 / 4.961 | +0.686 | -0.029 | +0.024 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rzlavsx3) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/agusetv3) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kcn7ro0b) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7s81f0ez) |
| bonsai | 0.002 | 1 | 32.303 / 2.512 | 32.301 / 2.521 | 32.943 / 2.556 | 32.361 / 2.512 | 32.921 / 2.555 | +0.622 | +0.065 | -0.022 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/yxuhd9bj) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lmdqqmw4) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fuf62q16) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7ssl0u3u) |
| bonsai | 0.008 | 1 | 30.539 / 0.958 | 30.526 / 0.956 | 30.915 / 0.967 | 30.550 / 0.956 | 30.899 / 0.967 | +0.368 | +0.024 | -0.015 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/bzacmg8m) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9w6se0rt) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/edtcr94r) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/vsv9fzrw) |

1本の中の揺れ（CとAの評価、30,250〜32,500回の10回を最後のサイズにそろえ、直線を引いた残りの標準偏差 dB）：

| シーン | λ | seed | C：評価の数 / 残りのSD | C：最初 → 最後 dB | A：評価の数 / 残りのSD | A：最初 → 最後 dB |
|---|---|---|---|---|---|---|
| counter | 0.0006 | 0 | 10 / 0.036 | 29.843 → 29.842 | 10 / 0.051 | 30.026 → 30.257 |
| counter | 0.002 | 0 | 10 / 0.058 | 29.274 → 29.396 | 10 / 0.046 | 29.589 → 29.806 |
| counter | 0.008 | 0 | 10 / 0.079 | 27.921 → 28.290 | 10 / 0.072 | 28.089 → 28.421 |
| kitchen | 0.0006 | 0 | 10 / 0.080 | 31.580 → 31.699 | 10 / 0.086 | 31.796 → 32.202 |
| kitchen | 0.002 | 0 | 10 / 0.071 | 31.036 → 31.156 | 10 / 0.065 | 31.252 → 31.550 |
| kitchen | 0.008 | 0 | 10 / 0.064 | 29.283 → 29.370 | 10 / 0.037 | 29.448 → 29.634 |
| bonsai | 0.0006 | 0 | 10 / 0.070 | 32.989 → 32.927 | 10 / 0.074 | 33.316 → 33.724 |
| bonsai | 0.002 | 0 | 10 / 0.051 | 32.297 → 32.343 | 10 / 0.072 | 32.549 → 32.930 |
| bonsai | 0.008 | 0 | 10 / 0.040 | 30.486 → 30.481 | 10 / 0.045 | 30.647 → 30.868 |
| counter | 0.0006 | 1 | 10 / 0.041 | 29.909 → 29.897 | 10 / 0.036 | 30.071 → 30.258 |
| counter | 0.002 | 1 | 10 / 0.023 | 29.509 → 29.564 | 10 / 0.039 | 29.641 → 29.836 |
| counter | 0.008 | 1 | 10 / 0.027 | 28.378 → 28.388 | 10 / 0.029 | 28.452 → 28.608 |
| kitchen | 0.0006 | 1 | 10 / 0.060 | 31.545 → 31.709 | 10 / 0.074 | 31.853 → 32.209 |
| kitchen | 0.002 | 1 | 10 / 0.058 | 30.881 → 31.090 | 10 / 0.069 | 31.166 → 31.507 |
| kitchen | 0.008 | 1 | 10 / 0.056 | 29.355 → 29.437 | 10 / 0.046 | 29.565 → 29.791 |
| bonsai | 0.0006 | 1 | 10 / 0.088 | 32.967 → 32.973 | 10 / 0.077 | 33.293 → 33.682 |
| bonsai | 0.002 | 1 | 10 / 0.076 | 32.190 → 32.301 | 10 / 0.082 | 32.537 → 32.943 |
| bonsai | 0.008 | 1 | 10 / 0.058 | 30.444 → 30.526 | 10 / 0.039 | 30.704 → 30.915 |

- Cの残りのSDの中央値：0.058 dB（18本）
- Aの残りのSDの中央値：0.058 dB（18本）

streamごとのバイトの差（18の出発点の平均、KB）：

| 比べ | feat | offset | gaussian_scaling | position_scaling | anchor_latent | offset_mask | geom | ファイル全体 |
|---|---|---|---|---|---|---|---|---|
| A vs C | +44.7 | +6.7 | +1.7 | +1.4 | +4.2 | +0.0 | +0.0 | +58.7 |
| C vs O3 | +0.5 | +0.0 | +0.8 | -0.1 | +1.5 | +0.0 | +0.0 | +2.9 |
| A vs O3 | +45.2 | +6.7 | +2.5 | +1.4 | +5.8 | +0.0 | +0.0 | +61.6 |
<!-- results:end -->
