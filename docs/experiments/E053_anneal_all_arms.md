# E053：新テーマの各系に、学習率を下げきる段（E052のA）を当てて読み直す（153本から。記述）

- 作成：2026-12-03 09:13（目的・読み方・その後の分岐は、結果を見る前に固定） / 状態：部分aは完了（153本、12-07 00:59）。部分bのOS・OSDも完了（36本、12-07 08:41）。部分bの残りの系は、出発点の18本が揃いしだい回す。部分c（E051のGDb・GMb、36本）も完了（12-12 09:24）
- 位置付け：
  - [E052](E052_end_of_training.md)の事前の分岐(i)。H52-Nが成立したので、事前登録する。
  - E052では、O3の18本から、学習率を1/100まで下げながら2,500回続けた（A）。その結果：
    - 最後の学習率のまま続けたCより、+0.413 ± 0.039 dB良かった。
    - 終わりの揺れ（視点の順だけが違う2本の差のRMS）は、0.110 dBから0.018 dBになった。
  - 新テーマの系どうしの差は+0.02〜+0.07 dBで、終わりの揺れより小さかった。各系にAを当てると、次の2つが分かる。
    - (1) 終わりの揺れが消えた状態で、系どうしを比べ直せる。
    - (2) Aの得が系によって違うか（例：学習の終わりに不安定な系ほど得をするか）が分かる。
  - これまでの各実験の判定は、30,000回の結果のまま変えない。この実験は記述で、新しい判定はない。Aの段を、これからの手順に入れるかは、[E054](E054_anneal_recipe.md)が決める。
  - 外部のレビュー（[研究ログ](../research_log/2026-12-03_e052_verdict_and_review.md)）のP0（基準の学習を安定させる）にあたる。
- 見込み（E052の記述から）：系どうしの1点の揺れは、Aの後も約0.07 dB残る（同じ系のseed 1 vs seed 0のRMS 0.068 dB）。18点の対応のある比べの2 SEは約0.03 dBになる。

## 方法

### Aの段（E052のAと同じ。途中の評価だけ省く）

- 出発点：各runの`checkpoints/final.pt`（30,000回）。
- [`gsclab.models.warmstart`](../../src/gsclab/models/warmstart.py)で、その系の学習のモジュール（`warm.module`）のまま続ける。
  - `warm.iterations=2500`、`warm.optimizer=keep`（Adamの状態も読み込む）、`warm.anneal=0.01`（どの群の学習率も、最後の値から1/100まで、指数で下げる）。
  - `warm.eval_interval=0`（途中の評価なし。最後の評価は、いつもどおり行う）。
  - `train.seed`は、出発点と同じ。
  - そのほかの設定（λ、系の設定、共有の部品のファイル）も、出発点の`launch.json`のまま（[`gsclab.anneal_run`](../../src/gsclab/anneal_run.py)が作る）。
- 共有して送らない部品（PD・P・GM・GD・GDNの、DL3DVで学んだ部品）は、出発点と同じく固定のまま（最適化の群に入らない）。
- maskは、出発点のまま（刈り込みなし）。
- 終わったら、通常のrunと同じく、実bitstreamに符号化し、復号して、テスト視点で評価する。台帳と`decode_check`を通す。

### 系と出発点（153本）

| 系 | 中身 | 出発点（seed 0 / seed 1） | 本数 |
|---|---|---|---|
| O3 | Orbit-T（基準） | E023 / E039 | 18 |
| P | 共有の確率モデル（辞書なし、送らない） | E045 / E045 | 18 |
| PD | 共有の確率モデル＋辞書（送らない） | E041 / E043 | 18 |
| GM | 共有の幾何の符号器（送らない） | E047 / E047 | 18 |
| GD | GM＋幾何の辞書（1項目に潰れた） | E047 / E047 | 18 |
| GDN | 正規化した幾何の辞書（潰れない） | E049 / E049 | 18 |
| G | 幾何の符号器をシーンごとに学んで送る | E047 / E047 | 18 |
| OD | シーンごとの辞書（融合した文脈） | E033 / E043 | 18 |
| O0 | 公式のCOSA（float） | E023 / （E043のpart b、まだない） | 9 |

- O3は、この実験の手順で回し直す（E052のAは、途中の評価が10回入る）。
  - E052のAと、この実験のO3との差は、途中の評価のあり・なしだけである。両者の同じサイズでの差のRMSを記録する（E052のA′ − Aの0.018 dBが目安）。
  - 比べには、この実験のO3を使う。
- 後から足す（同じ手順。部分b）：
  - O0のseed 1（E043のpart b）、OS・OSD（E037・E043のpart c）。
  - これから終わる系：E051のGDb・GMb、E046のPD24・P24、E048のAD・A、E038・E042・E044のSB・SBF・SBP。
  - 各系の18本が揃った時点で回す。部分bの系も、読み方と分岐は同じである。

## 読み方（事前に固定。記述で、判定ではない）

- 指標：実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS。
- 同じサイズでの差：d = ΔPSNR − k · ln(サイズの比)。
  - kは、比べる相手の系の、同じ段の曲線（同じシーン・seed）の、その点の局所の傾き（[`two_seeds.slopes`](../../src/gsclab/analysis/two_seeds.py)）。
  - 同じ段とは、30,000回どうしなら30,000回、Aどうしなら Aの後のことである。
- R1（Aの得、系ごと）：各系の、Aの後 vs 30,000回。18点の対応のある比べ、BD-rate（2 seedの平均曲線、PCHIP）、BD-PSNR。
- R2（系どうしの比べ、Aの後）：30,000回どうしの値と並べる。
  - 辞書のあり・なし：PD vs P、GD vs GM、GDN vs GM、OD vs O3。
  - 共有かシーンごとか：GM vs G。
  - 基準との比べ：各系 vs O3。各系 vs O0（seed 0の9点）。
- R3（seedの揺れ）：各系の、seed 1 vs seed 0の同じサイズでの差のRMS（30,000回とAの後）。
- R4（streamの差）：Aの後 − 30,000回の、streamごとのバイト（系ごと、18点の平均）。
- 「見える差」の規則：Aの後の対応のある比べで、平均 > 2 SE、かつdrop-oneの最小値 > 0（[`two_seeds.noise_aware`](../../src/gsclab/analysis/two_seeds.py)）。

## その後の分岐（事前に固定）

- 辞書のあり・なしの組（PD vs P、GD vs GM、GDN vs GM、OD vs O3）のどれかで、Aの後に、辞書ありが「見える差」で上回った場合：
  - その形を、2 seedで事前登録し直す。手順は[E054](E054_anneal_recipe.md)のもの（Aの段を含む）にする。
  - 対照に、同じ容量のMLPと、ランダムに固定した辞書を入れる（[RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §7の候補16）。
- どの組でも見えなかった場合：
  - 「これらの形の辞書の効き目は、Aの後の18点で分けられる大きさ（約0.03 dB）より小さい」と記録する。
  - 新テーマの次の形は、§7の候補11〜16から、一つずつ事前登録する。中心は、送る重み・副情報を置き換える側である。
- 系の並び（各系 vs O3）が、30,000回とAの後とで入れ替わる組があれば、記録する。どちらの判定も変えない。

## 実行

- 試運転（判定に使わない）：`scripts/train/trial_E053.sh`。
  - 系の学習のモジュールごとに、counter λ0.002 seed 0の出発点から回す。モジュールは、`scaffold_codec.train`（O0）、`cosa_orbit_dict`（OD）、`cosa_shared_prior`（PD）、`cosa_orbit_geo`（GDN・G）。
  - K = 0・`warm.optimizer=keep`の続けが、出発点の`scene.bin`をbit単位で再現すること（読み込みの確認）。
  - K = 20・`warm.anneal=0.01`の続け（解像度1/4）が、台帳（成分の合計が`scene.bin`の実バイトと一致）と`decode_check`を通ること。
  - 共有の部品が、出発点と同じ値のままであること。
  - 最大のGPUメモリを記録する。
- キュー：tmux `e053`、`scripts/train/queue_E053.sh`。試運転 → 153本 → 解析。
  - 系の順：O3、P、PD、GM、GD、GDN、G、OD、O0。各系の中は、λ0.002・0.008・0.0006 × counter・kitchen・bonsai × seed 0・1の順。
  - GPUの取り分：O3のrunと同じ（counter 7.8、kitchen 9.0、bonsai 9.6 GB）。止まったら、1.5 GB足してもう一度回す。
  - GPUの順番（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)）：E043のpart cの後、E051の前。
    - 理由：E052の分岐(i)で約束した読み直しで、1本が短い（約15分）。
    - E051・E046・E048の比べを読む前に、Aの後の揺れと、辞書の組の差の大きさを知っておく。
- 解析：`python -m gsclab.analysis.anneal_all`（下の結果の表を自動で書く）。
- 部分b（12-07 01:07に足した）：tmux `e053b`、[`scripts/train/queue_E053b.sh`](../../scripts/train/queue_E053b.sh)。
  - OS・OSD（学習のモジュールは`cosa_orbit_slices`で、部分aの試運転に入っていない）。試運転（`scripts/train/trial_E053.sh OS OSD`。確かめることは部分aと同じ）→ OSの18本 → OSDの18本 → 解析。各系の中の順と、GPUの取り分は部分aと同じ（OS・OSDは、30,000回でもO3の取り分で回った）。
  - GPUの順番：E053のすぐ後、E058の前。事前の規則（各系の18本が揃った時点で回す）どおりで、OSD vs OSは辞書の組として分岐の対象になる。E055の結果で次の形を決める前に、読んでおく。
  - 解析は、部分aと同じ表に、OS・OSDの行を足す。辞書の組にOSD vs OSを足した（`gsclab.analysis.anneal_all`の`PART_B`）。
- 部分c（12-11 00:39に足した）：tmux `e053c`、[`scripts/train/queue_E053c.sh`](../../scripts/train/queue_E053c.sh)。
  - [E051](E051_pretrain_seed.md)のGDb・GMb（GD・GMと同じ形で、共有のブロックを学ぶ段のseed 1で学んだもの）。GDbの18本 → GMbの18本 → 解析。各系の中の順と、GPUの取り分は部分aと同じ（GD・GMは、O3の取り分で回った）。
  - 試運転は回さない。学習のモジュールは`cosa_orbit_geo`で、部分aの試運転（GDN・G）が確かめ、部分aでGD・GMを回したものと同じである。代わりに、各runの後、共有の送らない部分が、出発点の共有のブロック（GD6b・GM6b）の値のままであることを確かめる（試運転と同じ確かめ。通らなければキューを止める）。
  - GPUの順番：部分bのすぐ後、E058の前。事前の規則（各系の18本が揃った時点で回す）どおりである。
  - 解析は、同じ表にGDb・GMbの行を足す（`gsclab.analysis.anneal_all`の`PART_C`）。
    - 辞書の組に、GDb vs GMbを足した。分岐は、ほかの辞書の組と同じである。
    - 記述の組に、GDb vs GDとGMb vs GMを足した（同じ形の、2つの学ぶ段どうし。E051のH51-Pを、Aの後で見たもの）。この2つは、事前の分岐の対象ではない。

## 経過（判定に使わない）

- 2026-12-03 09:48、キュー（tmux `e053`）を始めた。試運転がGPUの空きを待っている。
  - 空きは、E043のpart cの最後の1本（ODのseed 1、bonsai λ0.0006、08:37に開始）が終わると、GPUの順番どおりこのキューに回る。
  - 解析（[`gsclab.analysis.anneal_all`](../../src/gsclab/analysis/anneal_all.py)）は、30,000回どうしの比べを、これまでの記録と同じ値で出すことを確かめた（例：GDN vs GMは−0.016 ± 0.016 dB、GD vs O0（seed 0）は+0.074 ± 0.018 dB）。
  - 解析の表には、まだ出発点が揃っていないODのseed 1の1点（17/18）も、揃いしだい入る。
- 12-03 12:20〜21:57、作業のセッションが切れて、記録していなかった。12-03 22:03に、終わった時刻（`results.json`の時刻）を添えて書いた。
  - 試運転は12:58:27に通った（5つのモジュールで、K = 0の続けが出発点の`scene.bin`をbit単位で再現した。20回の続けで台帳と`decode_check`が通り、PD・GDNの共有の部品は変わらなかった）。
  - 24本が終わった（O3の18本、Pのλ0.002の6本）。どれも台帳と`decode_check`が通った。終わった時刻とW&B：O3 counter 0.002 s0（13:15）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2bis5r6r)、O3 counter 0.002 s1（13:25）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hdcqtu2m)、O3 kitchen 0.002 s0（13:44）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qtysypzf)、O3 kitchen 0.002 s1（14:01）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8jwa5rct)、O3 bonsai 0.002 s0（14:18）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3f85lz3l)、O3 bonsai 0.002 s1（14:33）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2dn1avzd)、O3 counter 0.008 s0（14:49）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gnb1iqf1)、O3 counter 0.008 s1（15:05）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/d93mlrqp)、O3 kitchen 0.008 s0（15:24）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sfrg0879)、O3 kitchen 0.008 s1（15:39）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gzl9oro3)、O3 bonsai 0.008 s0（15:52）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pjrlea0n)、O3 bonsai 0.008 s1（16:20）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/m703bj93)、O3 counter 0.0006 s0（16:56）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/u5y45m8c)、O3 counter 0.0006 s1（17:13）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/xo2xnsoe)、O3 kitchen 0.0006 s0（17:49）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zqretm83)、O3 kitchen 0.0006 s1（18:17）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/axw32yan)、O3 bonsai 0.0006 s0（18:53）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/cfp9r98i)、O3 bonsai 0.0006 s1（19:08）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zna0njnn)、P counter 0.002 s0（19:41）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5rfvvzz2)、P counter 0.002 s1（20:02）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sxshgwl6)、P kitchen 0.002 s0（20:31）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8yf21wve)、P kitchen 0.002 s1（20:56）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sp6x663a)、P bonsai 0.002 s0（21:21）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/r6cy2ctd)、P bonsai 0.002 s1（21:47）[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/05yk9j9f)。
  - 記述（下の自動の表）：
    - O3のAの得は+0.443 ± 0.033 dB（18点すべて正）、BD-rateは−26.31% / −10.38% / −5.70%。E052のA（+0.445）と同じである。
    - この実験のO3とE052のAとの差のRMSは0.013 dB。途中の評価のあり・なしは効かない（E052のA′ − Aの0.018 dBより小さい）。
    - O3のseed 1 vs seed 0のRMSは、30,000回の0.225 dBから、Aの後に0.084 dBになった。
    - Pのλ0.002の6点で、Aの得は+0.440 ± 0.040 dB。P vs O3は、Aの後どうしで−0.063 ± 0.038 dB（30,000回どうしの18点では−0.051 ± 0.041 dB）。
  - 12-03 21:52〜21:56のどこかでマシンが再起動し、tmuxのキューがすべて止まった（原因は分からない。ログの最後の書き込みは21:52、再起動は21:56）。このキューは、Pのbonsai λ0.002 seed 1（21:47）の後、次のrunを始める前だった。途中で止まったrunはない。
  - 22:00に、止まっていた14のキューを入れ直した。入れ直しの直後に、次のことが起きた。
    - 上位のE037とE053は、終わったrunの`decode_check`をやり直している間、GPUの空きを求めない。そのため、下位のキューが先に枠を取った。
    - E055（E053の次）は、Scaffold-GSの学び直しを21:59に始めた（そのまま回す）。
    - E051のa・bは、学ぶ段を22:00:42に始めた。数十秒のうちに、PIDを指定して止めた。
    - E051から下のキュー（E051・E046・E048・E042・E038・E043のb・E044）は、いったん止めた。E037とE053のjobが始まってから入れ直す。
    - 文字付きのキュー（e043cなど）を最初に大文字の名前で起動したため、gpuroomが呼び出し元のキューを判定できなかった。すぐに止めて、正しい名前で入れ直した。
- 12-04 11:44、Pの18本が11:42に揃った（12-03 22:12からの12本も、どれも台帳と`decode_check`が通った。W&Bのリンクは`docs/experiments/runs.jsonl`）。記述（下の自動の表）：
  - PのAの得は+0.432 ± 0.028 dB（18点すべて正）。O3（+0.443）とほぼ同じ。
  - P vs O3は、30,000回どうしで−0.051 ± 0.041 dB、Aの後どうしで−0.072 ± 0.028 dB（18点のうち5点が正）。Aの後のBD-rateは+6.03% / +3.47% / +3.06%、BD-PSNRは−0.081 dB。Aの段で揺れが減った分、Pが悪いことがはっきりした。
  - 同じ系のseed 1 vs seed 0のRMSは、O3では0.225 → 0.084 dBに減ったが、Pでは0.199 → 0.185 dBで、ほとんど減らない。
  - 次の系はPD（辞書あり）。
- 12-04 14:10〜12-06 03:03、作業のセッションが切れて、記録していなかった。12-06 03:11に、終わった時刻（`results.json`の時刻）を添えて書いた。21本が終わり、どれも台帳と`decode_check`が通った。

    | 終わり | 系 | シーン | λ | seed | Aの後：PSNR / MB | W&B |
    |---|---|---|---|---|---|---|
    | 12-04 14:14 | PD | bonsai | 0.002 | 0 | 32.823 / 2.616 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fs8k4gew) |
    | 12-04 14:50 | PD | bonsai | 0.002 | 1 | 32.797 / 2.593 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rcmwc62l) |
    | 12-04 15:10 | PD | counter | 0.008 | 0 | 28.515 / 1.083 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rsy1dbbq) |
    | 12-04 15:30 | PD | counter | 0.008 | 1 | 28.433 / 1.076 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/j6bw03c8) |
    | 12-04 15:49 | PD | kitchen | 0.008 | 0 | 29.483 / 0.963 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3xucpo1v) |
    | 12-04 16:11 | PD | kitchen | 0.008 | 1 | 29.401 / 0.936 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7xubsz47) |
    | 12-04 16:56 | PD | bonsai | 0.008 | 0 | 30.534 / 0.951 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4my92pg0) |
    | 12-04 17:22 | PD | bonsai | 0.008 | 1 | 30.372 / 0.915 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ap17v08a) |
    | 12-04 17:59 | PD | counter | 0.0006 | 0 | 30.248 / 5.789 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0ela83kr) |
    | 12-04 18:49 | PD | counter | 0.0006 | 1 | 30.228 / 5.781 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wes1gskk) |
    | 12-04 19:09 | PD | kitchen | 0.0006 | 0 | 32.201 / 6.246 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0ovc8xi9) |
    | 12-04 19:50 | PD | kitchen | 0.0006 | 1 | 32.135 / 6.253 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/69se1mam) |
    | 12-04 20:26 | PD | bonsai | 0.0006 | 0 | 33.656 / 5.178 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rg8k4re9) |
    | 12-04 20:52 | PD | bonsai | 0.0006 | 1 | 33.697 / 5.155 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5izub2bv) |
    | 12-04 21:30 | GM | counter | 0.002 | 0 | 29.846 / 3.150 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/jv2dwzd5) |
    | 12-04 22:12 | GM | counter | 0.002 | 1 | 29.861 / 3.148 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/46ettvaa) |
    | 12-04 22:51 | GM | kitchen | 0.002 | 0 | 31.527 / 3.017 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/10os6dw8) |
    | 12-04 23:39 | GM | kitchen | 0.002 | 1 | 31.559 / 3.004 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zcrehx2i) |
    | 12-05 00:00 | GM | bonsai | 0.002 | 0 | 32.938 / 2.559 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5lgjmewz) |
    | 12-05 00:41 | GM | bonsai | 0.002 | 1 | 32.957 / 2.553 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/l0h4elrg) |
    | 12-05 01:07 | GM | counter | 0.008 | 0 | 28.622 / 1.097 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/usosb7lw) |

  - PDの18本が揃った（12-04 20:52）。記述（下の自動の表）：PDのAの得は+0.420 ± 0.037 dB。PD vs Pは、Aの後どうしで−0.046 ± 0.038 dB（7/18）、BD-rate +0.75% / +3.66% / +4.05%。PD vs O3は、Aの後どうしで−0.112 ± 0.031 dB（3/18）。辞書の組（PD vs P）は、Aの後でも前に出ない。
  - GMは7本まで（GM vs O3は、Aの後どうしの7点で+0.047 ± 0.024 dB、5/7が正。途中の記述）。
  - 12-05 01:19ごろ、マシンが止まった（次の起動は12-06 03:02）。GM counter λ0.008 seed 1は、始まった直後に止まった。12-06 03:04にキューを入れ直し、このrunはやり直す。
- 12-06 06:24、GMの18本が揃った（06:20）。入れ直しの後の11本も、どれも台帳と`decode_check`が通った。

    | 終わり | 系 | シーン | λ | seed | Aの後：PSNR / MB | W&B |
    |---|---|---|---|---|---|---|
    | 12-06 03:44 | GM | counter | 0.008 | 1 | 28.631 / 1.102 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/75fffjol) |
    | 12-06 04:00 | GM | kitchen | 0.008 | 0 | 29.779 / 0.973 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/au5t0u56) |
    | 12-06 04:16 | GM | kitchen | 0.008 | 1 | 29.800 / 0.975 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ae8g859c) |
    | 12-06 04:28 | GM | bonsai | 0.008 | 0 | 30.964 / 0.973 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/s5fzlffd) |
    | 12-06 04:41 | GM | bonsai | 0.008 | 1 | 30.975 / 0.975 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/vif4wph7) |
    | 12-06 04:58 | GM | counter | 0.0006 | 0 | 30.261 / 5.697 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qm1pczt6) |
    | 12-06 05:16 | GM | counter | 0.0006 | 1 | 30.273 / 5.693 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rvsihcpn) |
    | 12-06 05:35 | GM | kitchen | 0.0006 | 0 | 32.185 / 6.100 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/36oyqyw8) |
    | 12-06 05:54 | GM | kitchen | 0.0006 | 1 | 32.191 / 6.117 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/h1qqo1ep) |
    | 12-06 06:08 | GM | bonsai | 0.0006 | 0 | 33.718 / 4.958 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1j0n85x6) |
    | 12-06 06:19 | GM | bonsai | 0.0006 | 1 | 33.681 / 4.984 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3mk0rkyj) |

  - 記述（下の自動の表）：
    - GMのAの得は+0.437 ± 0.036 dB（18点すべて正）。
    - GM vs O3：
      - 30,000回どうし：+0.042 ± 0.036 dB（9/18が正）。
      - Aの後どうし：+0.034 ± 0.013 dB（14/18が正、drop-oneの最小+0.026）。「見える差」の規則を満たす。
      - Aの後のBD-rate：−2.61% / −2.54% / −2.66%。BD-PSNR：+0.035 dB。
    - GMのseed 1 vs seed 0のRMSは、0.069 dB → 0.022 dB。
    - 並び（GM vs O3）は、30,000回とAの後とで入れ替わらない（どちらもGMが上）。事前の分岐の「入れ替わる組」には当たらない。
    - 読み（記述）：
      - この実験で、Aの後にO3を「見える差」で上回った系は、GMが初めてである（P・PDはO3より下）。
      - 得の大きさ（BD-rate約−2.6%）は、学習を変えない副の量の符号化（E056・E057・E059、合わせて−3.14%）と同じくらいである。2つが足し合わさるかは、まだ測っていない。
  - 次の系はGD。06:21:08に、counter λ0.002 seed 0を始めた（7.8 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/92qt1xin)）。
- 12-06 10:45、GDの18本が揃った（10:39）。18本とも、台帳（成分の合計 = `total` = `scene.bin`の実バイト）と`decode_check`が通った。終わった時刻は`results.json`の時刻。

    | 終わり | 系 | シーン | λ | seed | Aの後：PSNR / MB | W&B |
    |---|---|---|---|---|---|---|
    | 12-06 06:33 | GD | counter | 0.002 | 0 | 29.851 / 3.140 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/92qt1xin) |
    | 12-06 06:47 | GD | counter | 0.002 | 1 | 29.859 / 3.139 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1cgmpl93) |
    | 12-06 07:03 | GD | kitchen | 0.002 | 0 | 31.548 / 3.003 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6y7vwp00) |
    | 12-06 07:19 | GD | kitchen | 0.002 | 1 | 31.541 / 3.002 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qav7wiof) |
    | 12-06 07:33 | GD | bonsai | 0.002 | 0 | 32.972 / 2.555 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6whdp5hb) |
    | 12-06 07:47 | GD | bonsai | 0.002 | 1 | 32.938 / 2.550 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4my79e1r) |
    | 12-06 07:59 | GD | counter | 0.008 | 0 | 28.596 / 1.102 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kgbhuofl) |
    | 12-06 08:13 | GD | counter | 0.008 | 1 | 28.604 / 1.100 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7tm5i8eg) |
    | 12-06 08:25 | GD | kitchen | 0.008 | 0 | 29.744 / 0.972 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5k5a6ip0) |
    | 12-06 08:33 | GD | kitchen | 0.008 | 1 | 29.769 / 0.971 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wlw5mrn0) |
    | 12-06 08:46 | GD | bonsai | 0.008 | 0 | 30.978 / 0.977 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/d2lmsxxm) |
    | 12-06 08:58 | GD | bonsai | 0.008 | 1 | 30.959 / 0.977 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gxlv07qx) |
    | 12-06 09:14 | GD | counter | 0.0006 | 0 | 30.251 / 5.698 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qgnfn870) |
    | 12-06 09:29 | GD | counter | 0.0006 | 1 | 30.259 / 5.690 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mnjr4dba) |
    | 12-06 09:47 | GD | kitchen | 0.0006 | 0 | 32.177 / 6.103 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/i2dn5ttn) |
    | 12-06 10:06 | GD | kitchen | 0.0006 | 1 | 32.219 / 6.144 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/m1s84b40) |
    | 12-06 10:21 | GD | bonsai | 0.0006 | 0 | 33.711 / 4.985 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/76zsiwl7) |
    | 12-06 10:38 | GD | bonsai | 0.0006 | 1 | 33.720 / 4.990 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nyceb1tm) |

  - kitchen λ0.008 seed 1だけ、学びの段が速かった（8.0 it/s。ほかは約4.8 it/s）。E043のpart cが、counterとkitchenのrunの間（08:31〜08:33）でGPUを空けていたためで、2,500回は最後まで回っている（`ours_32500`）。
  - 記述（下の自動の表）：
    - GDのAの得は+0.423 ± 0.033 dB（18点すべて正）。BD-rateは−26.29% / −10.42% / −5.57%。
    - GD vs GM（辞書の組）：
      - 30,000回どうし：+0.010 ± 0.011 dB（10/18が正）。
      - Aの後どうし：−0.004 ± 0.005 dB（7/18が正、drop-oneの最小−0.007）。「見える差」の規則を満たさない。
      - Aの後のBD-rate：−0.18% / −0.41% / −0.05%。BD-PSNR：+0.000 dB。
      - 2 SEは0.010 dBで、見込み（系どうしで約0.03 dB）より細かい。
        - 点ごとの差（GD − GM）の標準偏差は0.022 dBで、同じ系のseedどうしの揺れ（Aの後のRMS：GM 0.022、GD 0.020 dB）と同じくらいである。
        - O3はAの後も揺れが大きい（0.084 dB）。そのため、O3との比べ（GM vs O3の点ごとの標準偏差0.055 dB）は粗くなる。
      - この細かさでも、GDの辞書の効き目は見えない。GDの辞書は、学ぶ段の中で1項目に潰れていた（E047）ので、見込みどおりである。
    - GD vs O3：
      - 30,000回どうし：+0.052 ± 0.032 dB（10/18が正）。
      - Aの後どうし：+0.030 ± 0.011 dB（12/18が正、drop-oneの最小+0.024）。「見える差」の規則を満たす。
      - Aの後のBD-rate：−2.78% / −2.92% / −2.70%。BD-PSNR：+0.035 dB。
      - GM vs O3（+0.034 ± 0.013 dB）とほぼ同じ大きさである。GDはGMに（潰れた）辞書を足した形なので、この得はGMの部分（共有の幾何の符号器）から来ると読む。
    - GDのseed 1 vs seed 0のRMSは、0.065 dB → 0.020 dB。
    - 並び（GD vs O3）は、30,000回とAの後とで入れ替わらない（どちらもGDが上）。GD vs GMの符号は、30,000回（+0.010）とAの後（−0.004）とで変わるが、どちらも1 SEほどの大きさで、事前の「入れ替わる組」（各系 vs O3）には当たらない。
    - 辞書の組は、ここまで2組が読めた。PD vs P（−0.046 ± 0.038 dB）とGD vs GM（−0.004 ± 0.005 dB）のどちらでも、辞書ありは「見える差」で上回らない。残りはGDN vs GMとOD vs O3。
  - 次の系はGDN。10:39:50に、counter λ0.002 seed 0を始めた（7.8 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2u86tced)）。
- 12-06 15:06、GDNの18本が揃った（15:05）。18本とも、台帳（成分の合計 = `total` = `scene.bin`の実バイト）と`decode_check`が通った。終わった時刻は`results.json`の時刻。

    | 終わり | 系 | シーン | λ | seed | Aの後：PSNR / MB | W&B |
    |---|---|---|---|---|---|---|
    | 12-06 10:53 | GDN | counter | 0.002 | 0 | 29.674 / 3.162 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2u86tced) |
    | 12-06 11:07 | GDN | counter | 0.002 | 1 | 29.867 / 3.142 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/vzfeycdx) |
    | 12-06 11:18 | GDN | kitchen | 0.002 | 0 | 31.553 / 3.001 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3mois5ur) |
    | 12-06 11:35 | GDN | kitchen | 0.002 | 1 | 31.540 / 3.015 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hksvc9mw) |
    | 12-06 11:50 | GDN | bonsai | 0.002 | 0 | 32.959 / 2.560 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/34tilgrd) |
    | 12-06 12:05 | GDN | bonsai | 0.002 | 1 | 32.899 / 2.563 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/bitgx52m) |
    | 12-06 12:19 | GDN | counter | 0.008 | 0 | 28.603 / 1.101 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/719hncis) |
    | 12-06 12:32 | GDN | counter | 0.008 | 1 | 28.606 / 1.102 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1541l0wq) |
    | 12-06 12:46 | GDN | kitchen | 0.008 | 0 | 29.785 / 0.975 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qdw6d6e4) |
    | 12-06 13:01 | GDN | kitchen | 0.008 | 1 | 29.813 / 0.975 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8sske3so) |
    | 12-06 13:14 | GDN | bonsai | 0.008 | 0 | 30.915 / 0.971 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8yewp6xr) |
    | 12-06 13:27 | GDN | bonsai | 0.008 | 1 | 30.939 / 0.975 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/somck9n7) |
    | 12-06 13:47 | GDN | counter | 0.0006 | 0 | 30.248 / 5.692 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6mrht6oo) |
    | 12-06 14:03 | GDN | counter | 0.0006 | 1 | 30.234 / 5.693 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/cyfldabf) |
    | 12-06 14:22 | GDN | kitchen | 0.0006 | 0 | 32.183 / 6.120 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1x5qx42z) |
    | 12-06 14:38 | GDN | kitchen | 0.0006 | 1 | 32.183 / 6.121 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zqa2feib) |
    | 12-06 14:48 | GDN | bonsai | 0.0006 | 0 | 33.694 / 4.979 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pvgjl5hj) |
    | 12-06 15:04 | GDN | bonsai | 0.0006 | 1 | 33.724 / 4.981 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ecu62ri6) |

  - 記述（下の自動の表）：
    - GDNのAの得は+0.432 ± 0.034 dB（18点すべて正）。BD-rateは−28.22% / −11.28% / −6.26%。
    - GDN vs GM（辞書の組）：
      - 30,000回どうし：−0.016 ± 0.016 dB（8/18が正）。
      - Aの後どうし：−0.020 ± 0.011 dB（6/18が正、drop-oneの最小−0.024・最大−0.011）。「見える差」の規則を満たさない（辞書ありは上回らない）。下回る向きでも、平均は1.8 SEで、2 SEに届かない。
      - Aの後のBD-rate：+2.55% / +2.54% / +2.49%。BD-PSNR：−0.029 dB。
      - いちばん大きい点は、counter λ0.002 seed 0（−0.175 dB）である。GDNのこのrunは、30,000回で既に低く（29.211 dB。GMは29.463 dB）、Aの後も低いまま（29.674 dB。GMは29.846 dB）。この点を除いても−0.011 dBで、向きは変わらない。
      - GDNの辞書は潰れない（E049）。辞書を使っている形でも、GMを上回らない。
    - GDN vs O3：
      - 30,000回どうし：+0.026 ± 0.036 dB（8/18が正）。
      - Aの後どうし：+0.014 ± 0.016 dB（10/18が正、drop-oneの最小+0.005）。「見える差」の規則を満たさない。
      - Aの後のBD-rate：−0.15% / −0.07% / −0.25%。BD-PSNR：+0.007 dB。
    - GDNのseed 1 vs seed 0のRMSは、0.127 dB → 0.071 dB。GM（0.022）・GD（0.020）ほどには減らない。上のcounter λ0.002の組（+0.199 dB）が大きい。
    - 並び（GDN vs O3）は、30,000回とAの後とで入れ替わらない（どちらもGDNが上。ただしどちらも見える差ではない）。
    - 辞書の組は、ここまで3組が読めた。PD vs P（−0.046 ± 0.038 dB）、GD vs GM（−0.004 ± 0.005 dB）、GDN vs GM（−0.020 ± 0.011 dB）のどれでも、辞書ありは「見える差」で上回らない。残りはOD vs O3（Gの次）。
  - 次の系はG。15:05:41に、counter λ0.002 seed 0を始めた（7.8 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8q4ewp5x)）。
- 12-06 19:28、Gの18本が揃った（19:25）。18本とも、台帳（成分の合計 = `total` = `scene.bin`の実バイト）と`decode_check`が通った。終わった時刻は`results.json`の時刻。

    | 終わり | 系 | シーン | λ | seed | Aの後：PSNR / MB | W&B |
    |---|---|---|---|---|---|---|
    | 12-06 15:18 | G | counter | 0.002 | 0 | 29.579 / 3.150 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8q4ewp5x) |
    | 12-06 15:32 | G | counter | 0.002 | 1 | 29.842 / 3.140 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/52n88pr9) |
    | 12-06 15:47 | G | kitchen | 0.002 | 0 | 31.544 / 2.992 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nbjshll0) |
    | 12-06 16:03 | G | kitchen | 0.002 | 1 | 31.579 / 2.988 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/oeud3xs3) |
    | 12-06 16:19 | G | bonsai | 0.002 | 0 | 32.905 / 2.555 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lm2sanuf) |
    | 12-06 16:33 | G | bonsai | 0.002 | 1 | 32.940 / 2.555 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/063a6vtn) |
    | 12-06 16:45 | G | counter | 0.008 | 0 | 28.608 / 1.106 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ykwdqhuc) |
    | 12-06 16:57 | G | counter | 0.008 | 1 | 28.633 / 1.102 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/jzwsoz60) |
    | 12-06 17:07 | G | kitchen | 0.008 | 0 | 29.779 / 0.971 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fx265txj) |
    | 12-06 17:21 | G | kitchen | 0.008 | 1 | 29.786 / 0.976 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/jhy0159j) |
    | 12-06 17:34 | G | bonsai | 0.008 | 0 | 30.962 / 0.975 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/f89u354f) |
    | 12-06 17:46 | G | bonsai | 0.008 | 1 | 30.916 / 0.975 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/f0xcwbwx) |
    | 12-06 18:01 | G | counter | 0.0006 | 0 | 30.248 / 5.688 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mjoargt8) |
    | 12-06 18:17 | G | counter | 0.0006 | 1 | 30.265 / 5.676 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zwvoc0b1) |
    | 12-06 18:34 | G | kitchen | 0.0006 | 0 | 32.203 / 6.097 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/v8t26sqn) |
    | 12-06 18:53 | G | kitchen | 0.0006 | 1 | 32.150 / 6.091 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ntwt1eg8) |
    | 12-06 19:09 | G | bonsai | 0.0006 | 0 | 33.735 / 4.973 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5x9ginnu) |
    | 12-06 19:24 | G | bonsai | 0.0006 | 1 | 33.650 / 4.974 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/c3fsltzd) |

  - 記述（下の自動の表）：
    - GのAの得は+0.499 ± 0.083 dB（18点すべて正）。BD-rateは−38.00% / −22.48% / −13.79%。ほかの系（+0.42〜+0.44 dB）より大きい。
      - 大きさは、counter λ0.002 seed 0の1点（+1.809 dB）が運んでいる。この点は、30,000回で崩れていた（27.732 dB。GMは29.463 dB）。Aの後は29.579 dBまで戻ったが、GM（29.846 dB）には届かない。
      - この点を除くと、+0.422 dB（drop-oneの最小）で、ほかの系と同じくらいである。
    - GM vs G（共有して送らないか、シーンごとに学んで送るか）：
      - 30,000回どうし：+0.088 ± 0.097 dB（8/18が正）。
      - Aの後どうし：+0.024 ± 0.015 dB（12/18が正、drop-oneの最小+0.009）。平均は1.6 SEで、「見える差」の規則を満たさない。
      - Aの後のBD-rate：−3.32% / −2.84% / −2.43%。BD-PSNR：+0.038 dB。
      - いちばん大きい点は、上のcounter λ0.002 seed 0（+0.267 dB）である。この点を除くと+0.009 dB。
    - G vs O3：
      - 30,000回どうし：−0.046 ± 0.101 dB（10/18が正）。
      - Aの後どうし：+0.010 ± 0.019 dB（10/18が正、drop-oneの最小+0.001）。「見える差」の規則を満たさない。
      - Aの後のBD-rate：+0.71% / +0.30% / −0.24%。BD-PSNR：−0.002 dB。
    - Gのseed 1 vs seed 0のRMSは、0.594 dB → 0.098 dB。
    - **並び（G vs O3）が、30,000回とAの後とで入れ替わった**（事前の分岐の「入れ替わる組」として記録する）。
      - 30,000回ではGが下（−0.046 dB）、Aの後ではGが上（+0.010 dB）。どちらの段でも、見える差ではない。
      - 30,000回の平均は、Gのcounter λ0.002 seed 0の崩れた点（O3より−1.665 dB）が下げていた。Aの後は、この点がO3より−0.222 dBまで戻った。
      - どの実験の判定も変えない（E047のH47-G（G vs O3）は、30,000回で不成立のまま）。
    - E047の3つの判定の比べを、Aの後と並べる（記述。判定は変えない）：

      | E047の仮説 | 比べ | 30,000回（E047の判定、2 seedの平均曲線のPSNRのBD-rate / BD-PSNR） | Aの後（この実験） |
      |---|---|---|---|
      | H47（成立） | GD vs O3 | −3.73% / +0.050 dB | −2.78% / +0.035 dB（+0.030 ± 0.011 dB、見える差） |
      | H47-D（成立） | GD vs GM | −2.86% / +0.026 dB | −0.18% / +0.000 dB（−0.004 ± 0.005 dB） |
      | H47-G（不成立） | G vs O3 | +16.39% / −0.154 dB | +0.71% / −0.002 dB（+0.010 ± 0.019 dB） |

      - H47の得は、Aの後も見える差で残る。
      - H47-Dの差は、Aの後に消える。E047では、この差を辞書ではなく、2つの学ぶ段（GD6・GM6）の符号器の重みの違いと読んだ。Aの後の比べからは、30,000回での差の多くは、学習の終わりの揺れだったと読む。
      - H47-Gの損は、ほとんどがcounter λ0.002 seed 0の崩れた点から来ていて、Aの後はほぼ消える。
  - 次の系はOD（辞書の組の最後、OD vs O3）。19:26:24に、counter λ0.002 seed 0を始めた（7.8 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/cdyply8l)）。
- 12-06 23:42、ODの18本が揃った（23:37）。18本とも、台帳（成分の合計 = `total` = `scene.bin`の実バイト）と`decode_check`が通った。終わった時刻は`results.json`の時刻。

    | 終わり | 系 | シーン | λ | seed | Aの後：PSNR / MB | W&B |
    |---|---|---|---|---|---|---|
    | 12-06 19:38 | OD | counter | 0.002 | 0 | 29.832 / 3.151 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/cdyply8l) |
    | 12-06 19:52 | OD | counter | 0.002 | 1 | 29.885 / 3.142 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/cvozq5h0) |
    | 12-06 20:05 | OD | kitchen | 0.002 | 0 | 31.532 / 3.013 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ye189eog) |
    | 12-06 20:21 | OD | kitchen | 0.002 | 1 | 31.558 / 3.007 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2kvkcn7e) |
    | 12-06 20:35 | OD | bonsai | 0.002 | 0 | 32.928 / 2.579 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/s7xvqqtm) |
    | 12-06 20:50 | OD | bonsai | 0.002 | 1 | 32.933 / 2.553 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7sschycm) |
    | 12-06 21:03 | OD | counter | 0.008 | 0 | 28.599 / 1.107 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7u2seqhr) |
    | 12-06 21:16 | OD | counter | 0.008 | 1 | 28.472 / 1.124 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/peibwccc) |
    | 12-06 21:31 | OD | kitchen | 0.008 | 0 | 29.708 / 0.984 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pcl1jjpk) |
    | 12-06 21:46 | OD | kitchen | 0.008 | 1 | 29.775 / 0.975 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qo82a2pg) |
    | 12-06 21:59 | OD | bonsai | 0.008 | 0 | 30.863 / 0.968 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/a7hfcebu) |
    | 12-06 22:11 | OD | bonsai | 0.008 | 1 | 30.870 / 0.966 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/za0ychij) |
    | 12-06 22:27 | OD | counter | 0.0006 | 0 | 30.246 / 5.712 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4vsobqld) |
    | 12-06 22:43 | OD | counter | 0.0006 | 1 | 30.244 / 5.684 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q7memiww) |
    | 12-06 23:01 | OD | kitchen | 0.0006 | 0 | 32.127 / 6.168 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/i0aclvil) |
    | 12-06 23:18 | OD | kitchen | 0.0006 | 1 | 32.173 / 6.120 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8v3ogi9r) |
    | 12-06 23:27 | OD | bonsai | 0.0006 | 0 | 33.697 / 4.991 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/avp76bpx) |
    | 12-06 23:36 | OD | bonsai | 0.0006 | 1 | 33.669 / 4.981 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zgz7xzto) |

  - 記述（下の自動の表）：
    - ODのAの得は+0.421 ± 0.034 dB（18点すべて正）。BD-rateは−25.97% / −9.92% / −5.41%。
    - OD vs O3（辞書の組）：
      - 30,000回どうし：+0.019 ± 0.035 dB（9/18が正）。
      - Aの後どうし：−0.005 ± 0.016 dB（5/18が正、drop-oneの最小−0.013・最大+0.005）。「見える差」の規則を満たさない。
      - Aの後のBD-rate：−1.56% / −1.37% / −1.19%。BD-PSNR：+0.011 dB。
      - 大きい2点は、counter λ0.008のseed 0（+0.137 dB）とseed 1（−0.171 dB）で、向きが逆である。
        - seed 0の方は、O3のこの点が30,000回で崩れていた点（E047）で、Aの後もO3が低い（28.446 dB。O3のseed 1は28.610 dB）。
        - seed 1の方は、ODのこの点が低い（28.472 dB。ODのseed 0は28.599 dB）。
      - E043のH33（OD vs O3、2 seedで成立、−2.29%）の基準を、Aの後の2 seedの平均曲線に当てると、−1.56% / −1.37% / −1.19%で満たす。一方、同じサイズでの比べでは18点のうち5点しか正でない。平らな曲線では、PSNRのBD-rateの1%が約0.012 dBにあたる（E047）ので、BD-rateの基準は、seedの揺れの中の差でも満たされる。判定は変えない。
    - ODのseed 1 vs seed 0のRMSは、0.065 dB → 0.063 dBで、ほとんど減らない（O3は0.225 → 0.084 dB）。
    - **並び（OD vs O3）が、30,000回とAの後とで入れ替わった**（事前の分岐の「入れ替わる組」として記録する）。30,000回ではODが上（+0.019 dB）、Aの後ではODが下（−0.005 dB）。どちらの段でも、見える差ではない。
    - 辞書の組の4つが揃った。事前の分岐を当てた（下の「結論」）。
  - 次の系はO0（seed 0の9本）。23:38:27に、counter λ0.002 seed 0を始めた（7.8 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/p74wiso0)）。
- 12-07 01:04、O0の9本が揃い（00:58）、キューが00:59に終わった。部分aの153本が揃った。9本とも、台帳（成分の合計 = `total` = `scene.bin`の実バイト）と`decode_check`が通った。O0の1本は約9分で、ほかの系（約13〜15分）より短い。

    | 終わり | 系 | シーン | λ | seed | Aの後：PSNR / MB | W&B |
    |---|---|---|---|---|---|---|
    | 12-06 23:45 | O0 | counter | 0.002 | 0 | 29.846 / 3.263 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/p74wiso0) |
    | 12-06 23:56 | O0 | kitchen | 0.002 | 0 | 31.540 / 3.083 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/d47ffkii) |
    | 12-07 00:05 | O0 | bonsai | 0.002 | 0 | 32.919 / 2.625 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8pew6jxx) |
    | 12-07 00:13 | O0 | counter | 0.008 | 0 | 28.547 / 1.162 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/81sisd07) |
    | 12-07 00:22 | O0 | kitchen | 0.008 | 0 | 29.663 / 0.998 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lu8qjh3u) |
    | 12-07 00:29 | O0 | bonsai | 0.008 | 0 | 30.795 / 0.983 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/h6z7amb7) |
    | 12-07 00:38 | O0 | counter | 0.0006 | 0 | 30.222 / 5.858 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mpq58u1r) |
    | 12-07 00:49 | O0 | kitchen | 0.0006 | 0 | 32.195 / 6.252 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/b36ru1gf) |
    | 12-07 00:58 | O0 | bonsai | 0.0006 | 0 | 33.697 / 5.115 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/c88g4ace) |

  - 記述（下の自動の表）：
    - O0のAの得は+0.406 ± 0.046 dB（9点すべて正）。BD-rateは−23.92% / −9.48% / −5.04%。ほかの系（+0.42〜+0.44 dB、Gは+0.499 dB）と同じくらいである。
    - O3 vs O0（seed 0の9点、kはO0の同じ段の曲線）：
      - 30,000回どうし：−0.022 ± 0.052 dB（6/9が正）。
      - Aの後どうし：+0.035 ± 0.016 dB（6/9が正、drop-oneの最小+0.023）。**見える差**。BD-rateは−2.17% / −4.03% / −3.88%、BD-PSNRは+0.034 dB。
      - 30,000回の平均を下げていたのは、O3のcounter λ0.008 seed 0の崩れた点（E047）で、O0との差は30,000回で−0.427 dB、Aの後で−0.023 dBである。この点を除く8点の平均は、30,000回で+0.028 dB、Aの後で+0.042 dBになる。
    - **並び（O0 vs O3）が、30,000回とAの後とで入れ替わった**（事前の分岐の「入れ替わる組」として記録する）。O0 vs O3（kはO3の同じ段の曲線）は、30,000回で+0.018 ± 0.050 dB（3/9が正）、Aの後で−0.035 ± 0.015 dB（3/9が正）。30,000回では見える差ではない。
      - これは記述で、[E023](E023_orbit_heldout.md)の判定（Orbit-Tの得は、開発に使っていないシーンへ持ち越されない。30,000回、9シーン）は変えない。2 seedで読むには、O0のseed 1（E043のpart b）が要る。
    - Gも、O0との並びが入れ替わった（30,000回−0.113 ± 0.198 → Aの後+0.051 ± 0.040 dB）。30,000回の差は、Gのcounter λ0.002 seed 0の崩れた点（O0との差−1.691 dB、Aの後−0.234 dB）が運んでいる。
    - 各系 vs O0は、下の「結論」にまとめた。
- 12-07 01:29、部分b（OS・OSD）の試運転が通った（01:22〜01:28。`outputs/E053/_trial`のOS_・OSD_、解像度1/4、counter λ0.002 seed 0から）。
  - K = 0・Adamを引き継ぐ続けは、OS・OSDとも、出発点の`scene.bin`をbit単位で再現した。出発点にない変数はなかった。
  - K = 20・1/100まで下げる続けは、下げきりを報告し、台帳と`decode_check`が通った（OS 3,054,056 B、OSD 3,049,699 B）。
  - 最大のGPUメモリ：OSが2.41 GB、OSDが2.59 GB（予約の大きさ）。部分aの系（2.2〜2.6 GB）と同じくらいである。
  - 最初のjob（OS counter λ0.002 seed 0）は、01:29:05に始まった（7.8 GB）。W&Bのリンクは、OSの18本の表に書く。E058の次のjobは、E055のjobが終わるまで待つ（GPUの順番で部分bが先）。
- 12-07 05:02、OSの18本が揃った（05:00:21）。18本とも、台帳（成分の合計 = `total` = `scene.bin`の実バイト）と`decode_check`が通った。1本は約12〜15分。続けてOSDの18本が始まった。

    | 終わり | 系 | シーン | λ | seed | Aの後：PSNR / MB | W&B |
    |---|---|---|---|---|---|---|
    | 12-07 01:41 | OS | counter | 0.002 | 0 | 29.849 / 3.109 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/d27x49o9) |
    | 12-07 01:55 | OS | counter | 0.002 | 1 | 29.858 / 3.103 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/m1ln0qjy) |
    | 12-07 02:10 | OS | kitchen | 0.002 | 0 | 31.522 / 2.961 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8bxebztp) |
    | 12-07 02:25 | OS | kitchen | 0.002 | 1 | 31.481 / 2.955 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/35a3l6ev) |
    | 12-07 02:35 | OS | bonsai | 0.002 | 0 | 32.876 / 2.501 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7hclh8xs) |
    | 12-07 02:45 | OS | bonsai | 0.002 | 1 | 32.878 / 2.509 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/d19scoh4) |
    | 12-07 02:52 | OS | counter | 0.008 | 0 | 28.541 / 1.076 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1s3pipet) |
    | 12-07 03:00 | OS | counter | 0.008 | 1 | 28.515 / 1.076 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/z893jgjk) |
    | 12-07 03:09 | OS | kitchen | 0.008 | 0 | 29.602 / 0.941 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/k9kediuk) |
    | 12-07 03:21 | OS | kitchen | 0.008 | 1 | 29.655 / 0.950 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pd0szo06) |
    | 12-07 03:33 | OS | bonsai | 0.008 | 0 | 30.785 / 0.968 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3xfaa53v) |
    | 12-07 03:41 | OS | bonsai | 0.008 | 1 | 30.773 / 0.947 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/58i76nhl) |
    | 12-07 03:55 | OS | counter | 0.0006 | 0 | 30.270 / 5.683 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ybho7kkt) |
    | 12-07 04:08 | OS | counter | 0.0006 | 1 | 30.257 / 5.667 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/k1gqmbur) |
    | 12-07 04:23 | OS | kitchen | 0.0006 | 0 | 32.185 / 6.090 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0cy55v2e) |
    | 12-07 04:36 | OS | kitchen | 0.0006 | 1 | 32.074 / 6.167 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0yvlnn7w) |
    | 12-07 04:48 | OS | bonsai | 0.0006 | 0 | 33.702 / 4.882 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/y38893h7) |
    | 12-07 04:59 | OS | bonsai | 0.0006 | 1 | 33.705 / 4.888 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/yfsat5ae) |

  - 記述（下の自動の表）：OSのAの得は+0.427 ± 0.037 dB（18点すべて正）。BD-rateは−25.60% / −10.38% / −5.87%で、ほかの系と同じくらいである。
- 12-07 08:41、OSDの18本が揃った（08:41:05）。18本とも、台帳（成分の合計 = `total` = `scene.bin`の実バイト）と`decode_check`（maskも一致）が通った。1本は約10〜15分。部分bのキュー（tmux `e053b`）は、08:41:36に解析を書いて終わった。

    | 終わり | 系 | シーン | λ | seed | Aの後：PSNR / MB | W&B |
    |---|---|---|---|---|---|---|
    | 12-07 05:12 | OSD | counter | 0.002 | 0 | 29.850 / 3.104 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/43mlcm3m) |
    | 12-07 05:26 | OSD | counter | 0.002 | 1 | 29.842 / 3.095 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/s2o1xnzt) |
    | 12-07 05:41 | OSD | kitchen | 0.002 | 0 | 31.509 / 2.961 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/bjblaczw) |
    | 12-07 05:56 | OSD | kitchen | 0.002 | 1 | 31.503 / 2.960 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rmobtqk2) |
    | 12-07 06:08 | OSD | bonsai | 0.002 | 0 | 32.861 / 2.524 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/uohguzii) |
    | 12-07 06:19 | OSD | bonsai | 0.002 | 1 | 32.875 / 2.512 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/bgers5hc) |
    | 12-07 06:29 | OSD | counter | 0.008 | 0 | 28.477 / 1.074 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hhvfb1iu) |
    | 12-07 06:40 | OSD | counter | 0.008 | 1 | 28.530 / 1.077 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5sp4wlfy) |
    | 12-07 06:51 | OSD | kitchen | 0.008 | 0 | 29.620 / 0.948 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hzur7yc1) |
    | 12-07 07:02 | OSD | kitchen | 0.008 | 1 | 29.633 / 0.955 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4hm7uyf6) |
    | 12-07 07:12 | OSD | bonsai | 0.008 | 0 | 30.764 / 0.952 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1ll1z2v9) |
    | 12-07 07:23 | OSD | bonsai | 0.008 | 1 | 30.773 / 0.952 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sjwanue7) |
    | 12-07 07:35 | OSD | counter | 0.0006 | 0 | 30.178 / 5.666 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ygwn85g8) |
    | 12-07 07:49 | OSD | counter | 0.0006 | 1 | 30.257 / 5.686 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/d6wzi8a9) |
    | 12-07 08:02 | OSD | kitchen | 0.0006 | 0 | 32.172 / 6.067 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/en8onpqv) |
    | 12-07 08:17 | OSD | kitchen | 0.0006 | 1 | 32.151 / 6.103 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6bxhxl2e) |
    | 12-07 08:28 | OSD | bonsai | 0.0006 | 0 | 33.670 / 4.903 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/awrzveco) |
    | 12-07 08:39 | OSD | bonsai | 0.0006 | 1 | 33.694 / 4.903 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/frbytrfr) |

  - 記述（下の自動の表）：OSDのAの得は+0.455 ± 0.042 dB（18点すべて正）。BD-rateは−23.85% / −9.65% / −4.58%。
- 2026-12-11 00:39、部分c（[E051](E051_pretrain_seed.md)のGDb・GMb）を足した（上の「実行」）。
  - GDbの18本は、12-09 22:57に揃っていた（E051のpart a）。事前の規則（各系の18本が揃った時点で回す）では、そのときにキューを足すはずだったが、足し忘れていた。そのあいだ、GPUの枠は、E051のpart b（GMb）とE042の段階Bの1本目に回った。
  - GMbの18本目（bonsai λ0.0006・seed 1）は、00:31:56から回っている。キューはGDbの18本を先に回し、GMbのjobの一覧はGDbの18本の後で読む。
  - 下の自動の表の「30,000回どうし」の欄には、GDb・GMbの比べが、揃った点から出る。E051の判定（H51-D・H51-DN・H51-P）は、E051のノートで、30,000回の値で行う。
- 2026-12-11 20:20、部分cのキュー（tmux `e053c`）を20:17:39に始めた。
  - 00:39にキューを用意したが、始めないまま、マシンが02:37ごろに止まった（20:11ごろに再起動）。
  - そのあいだに、GMbの18本は01:52にそろった。
  - 再起動の後、止まっていたキューを、GPUの順番どおりに1つずつ入れ直した。部分cは、その最初である。
  - 最初のjob（GDb counter λ0.002 seed 0、7.8 GB）は、20:18:19に始まった（[ifnovm6t](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ifnovm6t)）。
- 2026-12-12 03:44、部分cのGDbの18本のAの段が、03:42:21に終わった（1本17〜20分）。
  - 18本とも確かめを通った。
    - `decode_check`：全streamで半ステップ以内、maskは一致。
    - 共有の確かめ：共有の12のtensorが、gd6bと一致。
    - W&Bの記録：18本とも最後まで揃っている（W&Bのサーバーが503を返していた時間帯を含む）。
  - GMbの18本は、03:42:56に始まった（最初はGMb counter λ0.002 seed 0、7.8 GB）。
  - 自動の表のGDbの行（記述。分岐の対象の組GDb vs GMbは、GMbが揃ってから読む）：
    - R1（Aの後 vs 30,000回）：GDbの伸びは+0.429 ± 0.032 dB（18点すべて正）。ほかの系（+0.406〜+0.499 dB。最小はO0の9点、最大はG）の範囲の中にある（12-12 09:29に直した。前は、範囲を+0.423〜+0.443 dBと誤って書いていた）。
    - GDb vs GD（同じ形の、2つの学ぶ段。事前の分岐の対象ではない）：
      - 30,000回どうしは−0.035 ± 0.027 dB。Aの後どうしは−0.029 ± 0.015 dB（正は6/18、drop-oneの最小は−0.032）。
      - Aの後のBD-rateは、PSNR −0.32%・SSIM +0.12%・LPIPS +0.19%。BD-PSNRは−0.011 dB。
      - 平均を下げているのは3点で、Aの後も残った。
        - kitchen λ0.0006 seed 0：30,000回の崩れ（−0.429 dB）が、Aの後は−0.210 dB。
        - bonsai λ0.0006 seed 0：−0.075 dB → −0.133 dB。
        - counter λ0.008 seed 1：−0.186 dB → −0.123 dB。
      - ほかの15点は、−0.048〜+0.023 dBにある。kitchenの1点を除くと、−0.019 ± 0.011 dB（17点）。
      - Aの後のseedの揺れ（R3）は、GDbが0.095 dBで、GD（0.020 dB）やGM（0.022 dB）より大きい。
    - GDb vs O3（Aの後）：+0.001 ± 0.022 dB。GD vs O3は+0.030 ± 0.011 dB（見える差）。
      - BD-rateでは、GDb（−3.13% / −2.83% / −2.53%）とGD（−2.78% / −2.92% / −2.70%）は同じくらいである。
      - 対応のある比べでは、上の3点が、GDの持っていた差を消している。
  - [E071](E071_final_eval_geo.md)の読み方への含み（記述。E071の基準は変えない）：
    - E071は、学ぶ段を1回だけ（GD6、共有のブロックのseed 0）使う。
    - 開発用の3シーンでは、もう1つの学ぶ段（GDb）にすると、O3との対応のある差が+0.030 dBから+0.001 dBに変わった。変わった量は、E071が確かめる効き目の見込み（+0.01〜+0.03 dB）と同じくらいである。
    - そのため、E071の結果は「GD6という1つの学ぶ段での結果」として書く。学ぶ段のseedによる揺れは、E071の結果に含まれない。この限界を、E071のノートにも、結果の前に書いておく。
- 2026-12-12 09:29、部分cのGMbの18本のAの段が、09:23:37に終わった（1本17〜20分）。部分cの36本がそろい、最後の解析は09:24:47に終わった。
  - 18本とも確かめを通った。
    - `decode_check`：全streamで半ステップ以内、maskは一致。
    - 共有の確かめ：共有の4つのtensorが、gm6bと一致。
    - W&Bの記録：18本とも最後まで揃っている。
  - 読みは、結論の「GDb・GMbの18本ずつを足した読み」に書いた。

## 結論

### 辞書の組と、事前の分岐（2026-12-06 23:43。O3・P・PD・GM・GD・GDN・G・ODの144本。O0の9本は回っている）

- 辞書の組（記述。dBは同じサイズでの差、kは比べる相手の同じ段の曲線）：

  | 組 | 30,000回どうし | Aの後どうし | Aの後の2 SE | Aの後のPSNRのBD-rate / BD-PSNR | 見える差 |
  |---|---|---|---|---|---|
  | PD vs P | −0.042 ± 0.042 dB（8/18が正） | −0.046 ± 0.038 dB（7/18） | 0.076 dB | +0.75% / −0.014 dB | なし |
  | GD vs GM | +0.010 ± 0.011 dB（10/18） | −0.004 ± 0.005 dB（7/18） | 0.011 dB | −0.18% / +0.000 dB | なし |
  | GDN vs GM | −0.016 ± 0.016 dB（8/18） | −0.020 ± 0.011 dB（6/18） | 0.023 dB | +2.55% / −0.029 dB | なし |
  | OD vs O3 | +0.019 ± 0.035 dB（9/18） | −0.005 ± 0.016 dB（5/18） | 0.032 dB | −1.56% / +0.011 dB | なし |

- **事前の分岐：どの組でも、辞書ありは「見える差」で上回らなかった。** 事前に決めたとおり、次のように記録する。
  - 「これらの形の辞書の効き目は、Aの後の18点で分けられる大きさ（約0.03 dB）より小さい」。
    - 組ごとの分けられる大きさ（2 SE）は0.011〜0.076 dBである。PD vs Pが粗いのは、PのseedのRMSがAの後も大きいため（0.185 dB）。
    - 4組の平均は、どれも負である（−0.046〜−0.004 dB）。
  - 新テーマの次の形は、[RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §7の候補11〜16から、一つずつ事前登録する。中心は、送る重み・副情報を置き換える側である。
    - 候補11は[E055](E055_transfer_probe.md)として登録済みで、GPUの順番でE058の次に回る。
    - 候補20・21（12-06 05:33に足した。DCAEに忠実な辞書のブロック、SplatTok型の土台）は、この分岐を決めた後に足したもので、分岐の対象に入っていない。順番は、§7の追記のとおり、E055の結果を見てから決める。
  - 事前の分岐の「辞書の形を2 seedで事前登録し直す」は、当たらない。
- 適用の範囲：これらは、こちらの辞書の形についての結果である。headが1つ、LayerNormなし、出力を文脈に足す、問い合わせは文脈cだけ、大きさは9.6k個以下である（[文献メモ](../literature/2026-12-06_reference_check.md)）。DCAEの形を試したことにはならない。
- 系の並び（各系 vs O3）が、30,000回とAの後とで入れ替わった組：G（−0.046 → +0.010 dB）とOD（+0.019 → −0.005 dB）。どちらの段でも、見える差ではない。どの実験の判定も変えない。
- 各系 vs O3（Aの後どうし）：
  - GM +0.034 ± 0.013 dB、GD +0.030 ± 0.011 dB（どちらも見える差）。
  - GDN +0.014 ± 0.016、G +0.010 ± 0.019、OD −0.005 ± 0.016 dB。
  - P −0.072 ± 0.028、PD −0.112 ± 0.031 dB。
  - Aの後もO3を見える差で上回るのは、DL3DVで学んだ共有の幾何の符号器を持つGMとGDだけである。辞書を足しても（GD・GDN）、GMより良くならない。
- 残り：O0の9本（各系 vs O0）と、部分bの系は、揃いしだい同じ読み方で足す。

### O0の9本を足した読み（2026-12-07 01:04。部分aの153本が揃った）

- 各系 vs O0（Aの後どうし、seed 0の9点。kはO0の同じ段の曲線。記述）：

  | 系 | 30,000回どうし | Aの後どうし | Aの後のPSNR / SSIM / LPIPSのBD-rate | 見える差（Aの後） |
  |---|---|---|---|---|
  | GM | +0.058 ± 0.027 dB（7/9が正） | +0.082 ± 0.022 dB（9/9） | −4.12% / −6.46% / −6.78% | あり |
  | GD | +0.074 ± 0.018 dB（9/9） | +0.079 ± 0.020 dB（9/9） | −5.57% / −7.41% / −6.89% | あり |
  | GDN | +0.039 ± 0.038 dB（6/9） | +0.056 ± 0.031 dB（8/9） | −1.21% / −2.65% / −3.17% | なし |
  | G | −0.113 ± 0.198 dB（7/9） | +0.051 ± 0.040 dB（8/9） | +1.85% / −0.99% / −2.04% | なし |
  | OD | +0.041 ± 0.021 dB（8/9） | +0.042 ± 0.017 dB（8/9） | −3.01% / −5.25% / −5.15% | あり |
  | O3 | −0.022 ± 0.052 dB（6/9） | +0.035 ± 0.016 dB（6/9） | −2.17% / −4.03% / −3.88% | あり |
  | PD | −0.037 ± 0.033 dB（4/9） | −0.047 ± 0.027 dB（4/9） | +3.98% / +1.44% / +1.59% | なし |
  | P | −0.104 ± 0.061 dB（2/9） | −0.084 ± 0.042 dB（3/9） | +4.36% / +3.67% / +3.85% | なし |

- 並びの入れ替わり（各系 vs O3）に、O0が加わった：O0 vs O3は、30,000回+0.018 dB → Aの後−0.035 dB（上の経過）。入れ替わった組は、G・OD・O0の3つになった。どの実験の判定も変えない。
- 公式のCOSA（O0）との比べでも、Aの後に見える差で上回るのは、O3を土台にした系（O3、OD、GM、GD）である。最も大きいのはGM（+0.082 dB）とGD（+0.079 dB）である。同じseed 0の9点では、O3 vs O0（+0.035 dB）とGM vs O3（+0.047 ± 0.024 dB）・GD vs O3（+0.045 ± 0.019 dB）の和にほぼ等しい（18点のGM vs O3は+0.034 dB）。
- 共有の確率モデルの系（P・PD）は、Aの後もO0より下である。
- 部分b：OS・OSDの18本ずつは、E043のpart cで揃った（12-06 23:18）。事前の規則（各系の18本が揃った時点で回す）どおり、部分bとして回す（下の経過）。O0のseed 1は、E043のpart bを待つ。

### OSの18本を足した読み（2026-12-07 05:02。部分bの1つ目）

- OS vs O3（Aの後どうし、18点）：−0.013 ± 0.016 dB（9/18が正、drop-oneの最小 −0.020）。BD-rateは−0.44% / −2.81% / −3.34%、BD-PSNRは−0.001 dB。見える差ではない。
  - 30,000回どうしは+0.004 ± 0.035 dBだったので、並びが入れ替わった（事前に決めたとおり記録する）。どちらの段でも見える差ではない。入れ替わった組は、G・OD・O0・OSの4つになった。
- OS vs O0（seed 0の9点）：Aの後+0.046 ± 0.008 dB（9/9が正）で見える差。BD-rateは−3.03% / −6.65% / −7.29%。同じ9点でのO3 vs O0（+0.035 ± 0.016 dB）と同じくらいである。
- seedの揺れ（R3）：OSは30,000回の0.127 dBから、Aの後0.048 dBに減った。
- 辞書の組OSD vs OSは、OSDの18本（回っている）が揃ってから、部分aと同じ読み方と事前の分岐を当てる。

### OSDの18本を足した読み（2026-12-07 08:44。部分bの2つ目。辞書の組の5つ目）

- 辞書の組OSD vs OS（Aの後どうし、18点。kはOSの同じ段の曲線）：−0.010 ± 0.009 dB（6/18が正、drop-oneの最小−0.015）。2 SEは0.018 dB。BD-rateは+0.38% / +0.30% / +0.41%、BD-PSNRは−0.007 dB。**見える差ではない**。
  - OSDは、DCAEの確率モデルの形（特徴のスライスを順に復号し、スライスごとの問い合わせで64項目 × 8次元の辞書を読む。[E037](E037_feature_slices.md)）で、こちらの辞書の形の中では、DCAEに一番近い。
  - 30,000回どうしは−0.037 ± 0.037 dB（10/18）。その平均は、OSDのcounter λ0.0006 seed 0の崩れた点（E037。OSとの差は30,000回で−0.614 dB、Aの後で−0.090 dB）が運んでいた。この点を除く17点の平均は、30,000回で−0.003 dB、Aの後で−0.005 dBである。
- **事前の分岐：OSD vs OSでも、辞書ありは「見える差」で上回らなかった。** 12-06 23:43の記録は、5組でも変わらない。
  - 「これらの形の辞書の効き目は、Aの後の18点で分けられる大きさ（約0.03 dB）より小さい」。組ごとの2 SEは0.011〜0.076 dB（OSD vs OSは0.018 dB）で、5組の平均はどれも負である（−0.046〜−0.004 dB）。
  - 「辞書の形を2 seedで事前登録し直す」は、当たらない。新テーマの次の形は、12-06の分岐のとおり、E055の結果を見てから候補を一つずつ事前登録する。
  - E037のH37-Dの分岐の次の設計（シーンをまたいだ辞書で、送る費用を消す形）は、2 seed（E043のpart c、不成立）とAの後（ここ）の読み直しを見るまで始めないとしていた。どちらでも辞書の得は見えないので、始めない（E037に記録した）。
- 系の並び（OSD vs O3）：30,000回−0.033 ± 0.045 dB（7/18）、Aの後−0.022 ± 0.014 dB（7/18、drop-oneの最小−0.027）。どちらの段でも負で、並びは入れ替わらない。入れ替わった組は、G・OD・O0・OSの4つのままである。
- OSD vs O0（seed 0の9点）：30,000回−0.039 ± 0.060 dB（5/9）、Aの後+0.022 ± 0.007 dB（8/9、drop-oneの最小+0.018、見える差）。BD-rateは−2.57% / −6.90% / −7.42%。
  - 30,000回の平均は、同じ崩れた点（O0との差−0.513 dB、Aの後−0.022 dB）が運んでいた。この点を除く8点の平均は、30,000回で+0.020 dB、Aの後で+0.027 dBである。
- スライスの系（OS・OSD）は、O3に対して、PSNRのBD-rateがほぼ0（−0.44%・−0.07%）で、SSIM・LPIPSが−2.5〜−3.3%である。30,000回の2 seed（E043：OS vs O3で−0.78% / −2.89% / −3.28%）から、Aの後まで同じ形で残る。構造の指標の側で得をしている形に見える（記述。対応のある比べはPSNRだけで、SSIM・LPIPSの点ごとの雑音は測っていない）。
- seedの揺れ（R3）：OSDは30,000回の0.226 dBから、Aの後0.034 dBに減った。
- streamの差（R4）：Aの後のファイルの増加は+54.2 KBで、系の中で一番小さい（特徴が+40.9 KB。ほかの系は+43.9〜+47.7 KB）。
- 部分bの残り：O0のseed 1（E043のpart b）、E051のGDb・GMb、E046のPD24・P24、E048のAD・A、E038・E042・E044のSB・SBF・SBP。どれも、出発点の18本がまだ揃っていない。揃った時点で、同じ読み方と分岐を当てる（キューは、そのときに足す）。

### GDb・GMbの18本ずつを足した読み（2026-12-12 09:29。部分cの36本がそろった。辞書の組の6つ目）

- 辞書の組GDb vs GMb（Aの後どうし、18点。kはGMbの同じ段の曲線）：−0.016 ± 0.016 dB（8/18が正、drop-oneの範囲 −0.022〜−0.005）。2 SEは0.032 dB。**見える差ではない**。
  - 30,000回どうしは−0.009 ± 0.029 dB（11/18）。
  - 平均を下げているのは、GDbのλ0.0006・seed 0の2点である（30,000回 → Aの後）。
    - kitchen：−0.438 → −0.201 dB（GDbの30,000回の崩れ。[E051](E051_pretrain_seed.md)の経過）。
    - bonsai：−0.128 → −0.135 dB。
    - kitchenの1点を除く17点では−0.005 dB。18点の中央値は−0.010 dB。
  - BD-rate（2 seedの平均曲線）は、PSNR −2.40% / SSIM −1.43% / LPIPS −0.98%、BD-PSNR +0.012 dBで、対応のある比べと逆を向く。
    - 30,000回では−5.61% / −2.53% / −2.08%、BD-PSNR +0.035 dBだった（E051のH51-D）。
    - 曲線ごとのPSNRのBD-rateも、6本のうち5本が負である：kitchen −5.33% / −5.70%、bonsai −2.78% / +0.23%、counter −1.09% / −0.11%（seed 0 / seed 1）。
    - 逆を向く理由を、kitchen seed 0で確かめた。曲線は3点のPCHIPで、GDbのλ0.0006の点（PSNRが0.21 dB低い）が、λ0.008〜0.002のあいだの補間の形も変える。
      - 測った点では、GDbのファイルは、λ0.008で0.5%、λ0.002で0.13%小さいだけである（PSNRは+0.012 dB、+0.026 dB）。
      - 補間した曲線では、PSNRの範囲の中ほどで、GDbが8〜12%小さくなる。
      - 崩れた点そのものの損（重なるPSNRの範囲の上の端で+27%）は、範囲の上の端の狭い部分にしか入らない。
      - λ0.0006の点を除いた2点の曲線では、−1.47%である（3点では−5.33%）。
- **事前の分岐：GDb vs GMbでも、辞書ありは「見える差」で上回らなかった。** 12-06 23:43の記録は、6組でも変わらない。
  - 「これらの形の辞書の効き目は、Aの後の18点で分けられる大きさ（約0.03 dB）より小さい」。組ごとの2 SEは0.011〜0.076 dB（GDb vs GMbは0.032 dB）で、6組の平均はどれも負である（−0.046〜−0.004 dB）。
  - 「辞書の形を2 seedで事前登録し直す」は、当たらない。
  - 同じ形（潰れた幾何の辞書）の2つの学ぶ段をまとめた36点（GD・GDb vs GM・GMb、Aの後どうし）：−0.010 ± 0.008 dB（15/36が正）。30,000回どうしは+0.001 ± 0.015 dB（E051）。
- 記述の組（事前の分岐の対象ではない。E051のH51-P（学ぶ段どうしの差）を、Aの後で見たもの）：

  | 組 | 30,000回どうし | Aの後どうし | Aの後の2 SE | Aの後のt |
  |---|---|---|---|---|
  | GDb vs GD | −0.035 ± 0.027 dB（10/18） | −0.029 ± 0.015 dB（6/18、drop-oneの範囲 −0.032〜−0.019） | 0.029 dB | −1.99 |
  | GMb vs GM | −0.016 ± 0.019 dB（8/18） | −0.017 ± 0.008 dB（4/18、−0.021〜−0.012） | 0.016 dB | −2.20 |
  | 2つをまとめた36点 | −0.025 ± 0.016 dB（18/36） | −0.023 ± 0.008 dB（10/36、−0.025〜−0.018） | 0.017 dB | −2.81 |

  - H51-Pの規則（|平均| > 2 SE）をAの後に当てると、GMの側は届く（0.0174 > 0.0158 dB）。GDの側は、わずかに届かない（0.0292 < 0.0294 dB）。まとめた36点は届く。
    - これは記述である。E051の判定（30,000回で、どちらの組も差が見えない）は変えない。
  - Aの段で符号化の揺れが小さくなると、2つの形のどちらでも、seed 1の学ぶ段（GDb・GMb）は、seed 0の学ぶ段（GD・GM）より約0.02〜0.03 dB低い。
    - 学ぶ段は形ごとに2回だけなので、どちらの回が普通なのかは分からない。
    - 学ぶ段どうしの差は、Aの後の18点で分けられる大きさと同じくらいである。
- 各系 vs O3（Aの後どうし）：
  - GDbは+0.001 ± 0.022 dB（11/18）、GMbは+0.017 ± 0.014 dB（9/18、drop-oneの最小 +0.008）。どちらも見える差ではない。
    - 同じ形のseed 0の学ぶ段では、GD +0.030 ± 0.011 dB、GM +0.034 ± 0.013 dBで、どちらも見える差だった。
  - BD-rateは、GDb −3.13% / −2.83% / −2.53%、GMb −0.73% / −1.41% / −1.56%。
  - 12-06の「Aの後もO3を見える差で上回るのは、GMとGDだけ」は、seed 0の学ぶ段での読みである。seed 1の学ぶ段では、同じ形でも見える差にならない。
  - 並び（30,000回 → Aの後）：GDb +0.017 → +0.001 dB、GMb +0.026 → +0.017 dB。どちらも入れ替わらない。入れ替わった組は、G・OD・O0・OSの4つのままである。
- 各系 vs O0（seed 0の9点、Aの後どうし）：
  - GMbは+0.073 ± 0.021 dB（8/9、見える差）。BD-rateは−3.72% / −6.27% / −6.63%。
  - GDbは+0.038 ± 0.039 dB（7/9、見える差ではない）。BD-rateは−7.15% / −7.55% / −7.60%。
- R1（Aの得）：GMbは+0.435 ± 0.028 dB、GDbは+0.429 ± 0.032 dB（どちらも18/18が正）。ほかの系は+0.406〜+0.499 dB（最小はO0の9点、最大はG）で、その範囲の中にある。
- R3（seedの揺れ、Aの後）：GMbは0.034 dB、GDbは0.095 dB（kitchenの崩れの点が残るため）。GMは0.022 dB、GDは0.020 dB。
- R4（streamの差）：Aの後のファイルの増加は、GMbが+61.4 KB、GDbが+57.4 KB。
- [E071](E071_final_eval_geo.md)への含み（記述。E071の基準は変えない）：
  - 03:46に、E071の結果の前の限界として、「結論はGD6という1つの学ぶ段について書く」と記録した。
  - GMbがそろって、学ぶ段どうしの差の大きさが、2つの形で分かった（上の表。Aの後で−0.017〜−0.029 dB）。これも、E071のノートに、結果の前に書き足す。
- 部分bの残り：O0のseed 1（E043のpart b）、E046のPD24・P24、E048のAD・A、E038・E042・E044のSB・SBF・SBP。どれも、出発点の18本がまだ揃っていない。揃った時点で、同じ読み方と分岐を当てる（キューは、そのときに足す）。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.anneal_all` が自動生成。記述で、判定ではない）

runの数（Aの後 / 出発点）：O3 18/18、P 18/18、PD 18/18、GM 18/18、GD 18/18、GDN 18/18、G 18/18、OD 18/18、O0 9/9、OS 18/18、OSD 18/18、GDb 18/18、GMb 18/18

R1：各系の、Aの後 vs 30,000回（kはその系の30,000回の曲線）：

| 系 | 対応のある比べ | BD-rate PSNR / SSIM / LPIPS | BD-PSNR dB |
|---|---|---|---|
| O3 | +0.443 ± 0.033 dB（18点、正 18、drop-oneの最小 +0.429、見える差） | -26.31% / -10.38% / -5.70% | +0.431 |
| P | +0.432 ± 0.028 dB（18点、正 18、drop-oneの最小 +0.417、見える差） | -25.17% / -10.45% / -5.95% | +0.420 |
| PD | +0.420 ± 0.037 dB（18点、正 18、drop-oneの最小 +0.402、見える差） | -23.28% / -8.21% / -4.43% | +0.407 |
| GM | +0.437 ± 0.036 dB（18点、正 18、drop-oneの最小 +0.418、見える差） | -28.76% / -10.71% / -5.92% | +0.444 |
| GD | +0.423 ± 0.033 dB（18点、正 18、drop-oneの最小 +0.407、見える差） | -26.29% / -10.42% / -5.57% | +0.418 |
| GDN | +0.432 ± 0.034 dB（18点、正 18、drop-oneの最小 +0.415、見える差） | -28.22% / -11.28% / -6.26% | +0.437 |
| G | +0.499 ± 0.083 dB（18点、正 18、drop-oneの最小 +0.422、見える差） | -38.00% / -22.48% / -13.79% | +0.585 |
| OD | +0.421 ± 0.034 dB（18点、正 18、drop-oneの最小 +0.403、見える差） | -25.97% / -9.92% / -5.41% | +0.419 |
| O0 | +0.406 ± 0.046 dB（9点、正 9、drop-oneの最小 +0.371、見える差） | -23.92% / -9.48% / -5.04% | +0.397 |
| OS | +0.427 ± 0.037 dB（18点、正 18、drop-oneの最小 +0.408、見える差） | -25.60% / -10.38% / -5.87% | +0.422 |
| OSD | +0.455 ± 0.042 dB（18点、正 18、drop-oneの最小 +0.427、見える差） | -23.85% / -9.65% / -4.58% | +0.427 |
| GDb | +0.429 ± 0.032 dB（18点、正 18、drop-oneの最小 +0.415、見える差） | -25.19% / -9.98% / -5.15% | +0.414 |
| GMb | +0.435 ± 0.028 dB（18点、正 18、drop-oneの最小 +0.422、見える差） | -27.73% / -10.97% / -6.17% | +0.436 |

R2：系どうしの比べ（30,000回どうしと、Aの後どうし。kは比べる相手の、同じ段の曲線）：

| 比べ | 30,000回どうし | Aの後どうし | Aの後のBD-rate PSNR / SSIM / LPIPS | Aの後のBD-PSNR dB |
|---|---|---|---|---|
| PD vs P | -0.042 ± 0.042 dB（18点、正 8、drop-oneの最小 -0.069） | -0.046 ± 0.038 dB（18点、正 7、drop-oneの最小 -0.064） | +0.75% / +3.66% / +4.05% | -0.014 |
| GD vs GM | +0.010 ± 0.011 dB（18点、正 10、drop-oneの最小 +0.003） | -0.004 ± 0.005 dB（18点、正 7、drop-oneの最小 -0.007） | -0.18% / -0.41% / -0.05% | +0.000 |
| GDN vs GM | -0.016 ± 0.016 dB（18点、正 8、drop-oneの最小 -0.023） | -0.020 ± 0.011 dB（18点、正 6、drop-oneの最小 -0.024） | +2.55% / +2.54% / +2.49% | -0.029 |
| OD vs O3 | +0.019 ± 0.035 dB（18点、正 9、drop-oneの最小 -0.011） | -0.005 ± 0.016 dB（18点、正 5、drop-oneの最小 -0.013） | -1.56% / -1.37% / -1.19% | +0.011 |
| OSD vs OS | -0.037 ± 0.037 dB（18点、正 10、drop-oneの最小 -0.047） | -0.010 ± 0.009 dB（18点、正 6、drop-oneの最小 -0.015） | +0.38% / +0.30% / +0.41% | -0.007 |
| GDb vs GMb | -0.009 ± 0.029 dB（18点、正 11、drop-oneの最小 -0.020） | -0.016 ± 0.016 dB（18点、正 8、drop-oneの最小 -0.022） | -2.40% / -1.43% / -0.98% | +0.012 |
| GM vs G | +0.088 ± 0.097 dB（18点、正 8、drop-oneの最小 -0.008） | +0.024 ± 0.015 dB（18点、正 12、drop-oneの最小 +0.009） | -3.32% / -2.84% / -2.43% | +0.038 |
| GDb vs GD | -0.035 ± 0.027 dB（18点、正 10、drop-oneの最小 -0.041） | -0.029 ± 0.015 dB（18点、正 6、drop-oneの最小 -0.032） | -0.32% / +0.12% / +0.19% | -0.011 |
| GMb vs GM | -0.016 ± 0.019 dB（18点、正 8、drop-oneの最小 -0.023） | -0.017 ± 0.008 dB（18点、正 4、drop-oneの最小 -0.021） | +1.94% / +1.15% / +1.13% | -0.023 |
| P vs O3 | -0.051 ± 0.041 dB（18点、正 4、drop-oneの最小 -0.078） | -0.072 ± 0.028 dB（18点、正 5、drop-oneの最小 -0.080） | +6.03% / +3.47% / +3.06% | -0.081 |
| PD vs O3 | -0.088 ± 0.045 dB（18点、正 4、drop-oneの最小 -0.125） | -0.112 ± 0.031 dB（18点、正 3、drop-oneの最小 -0.123） | +6.83% / +7.07% / +7.14% | -0.101 |
| GM vs O3 | +0.042 ± 0.036 dB（18点、正 9、drop-oneの最小 +0.010） | +0.034 ± 0.013 dB（18点、正 14、drop-oneの最小 +0.026、見える差） | -2.61% / -2.54% / -2.66% | +0.035 |
| GD vs O3 | +0.052 ± 0.032 dB（18点、正 10、drop-oneの最小 +0.022） | +0.030 ± 0.011 dB（18点、正 12、drop-oneの最小 +0.024、見える差） | -2.78% / -2.92% / -2.70% | +0.035 |
| GDN vs O3 | +0.026 ± 0.036 dB（18点、正 8、drop-oneの最小 -0.006） | +0.014 ± 0.016 dB（18点、正 10、drop-oneの最小 +0.005） | -0.15% / -0.07% / -0.25% | +0.007 |
| G vs O3 | -0.046 ± 0.101 dB（18点、正 10、drop-oneの最小 -0.083） | +0.010 ± 0.019 dB（18点、正 10、drop-oneの最小 +0.001） | +0.71% / +0.30% / -0.24% | -0.002 |
| OS vs O3 | +0.004 ± 0.035 dB（18点、正 9、drop-oneの最小 -0.027） | -0.013 ± 0.016 dB（18点、正 9、drop-oneの最小 -0.020） | -0.44% / -2.81% / -3.34% | -0.001 |
| OSD vs O3 | -0.033 ± 0.045 dB（18点、正 7、drop-oneの最小 -0.061） | -0.022 ± 0.014 dB（18点、正 7、drop-oneの最小 -0.027） | -0.07% / -2.51% / -2.94% | -0.007 |
| GDb vs O3 | +0.017 ± 0.046 dB（18点、正 11、drop-oneの最小 -0.016） | +0.001 ± 0.022 dB（18点、正 11、drop-oneの最小 -0.008） | -3.13% / -2.83% / -2.53% | +0.025 |
| GMb vs O3 | +0.026 ± 0.037 dB（18点、正 9、drop-oneの最小 -0.007） | +0.017 ± 0.014 dB（18点、正 9、drop-oneの最小 +0.008） | -0.73% / -1.41% / -1.56% | +0.012 |
| O3 vs O0（seed 0） | -0.022 ± 0.052 dB（9点、正 6、drop-oneの最小 -0.034） | +0.035 ± 0.016 dB（9点、正 6、drop-oneの最小 +0.023、見える差） | -2.17% / -4.03% / -3.88% | +0.034 |
| P vs O0（seed 0） | -0.104 ± 0.061 dB（9点、正 2、drop-oneの最小 -0.124） | -0.084 ± 0.042 dB（9点、正 3、drop-oneの最小 -0.098） | +4.36% / +3.67% / +3.85% | -0.067 |
| PD vs O0（seed 0） | -0.037 ± 0.033 dB（9点、正 4、drop-oneの最小 -0.054） | -0.047 ± 0.027 dB（9点、正 4、drop-oneの最小 -0.061） | +3.98% / +1.44% / +1.59% | -0.049 |
| GM vs O0（seed 0） | +0.058 ± 0.027 dB（9点、正 7、drop-oneの最小 +0.045、見える差） | +0.082 ± 0.022 dB（9点、正 9、drop-oneの最小 +0.068、見える差） | -4.12% / -6.46% / -6.78% | +0.068 |
| GD vs O0（seed 0） | +0.074 ± 0.018 dB（9点、正 9、drop-oneの最小 +0.061、見える差） | +0.079 ± 0.020 dB（9点、正 9、drop-oneの最小 +0.065、見える差） | -5.57% / -7.41% / -6.89% | +0.081 |
| GDN vs O0（seed 0） | +0.039 ± 0.038 dB（9点、正 6、drop-oneの最小 +0.027） | +0.056 ± 0.031 dB（9点、正 8、drop-oneの最小 +0.042） | -1.21% / -2.65% / -3.17% | +0.033 |
| G vs O0（seed 0） | -0.113 ± 0.198 dB（9点、正 7、drop-oneの最小 -0.149） | +0.051 ± 0.040 dB（9点、正 8、drop-oneの最小 +0.034） | +1.85% / -0.99% / -2.04% | +0.001 |
| OD vs O0（seed 0） | +0.041 ± 0.021 dB（9点、正 8、drop-oneの最小 +0.032） | +0.042 ± 0.017 dB（9点、正 8、drop-oneの最小 +0.033、見える差） | -3.01% / -5.25% / -5.15% | +0.044 |
| OS vs O0（seed 0） | +0.044 ± 0.014 dB（9点、正 8、drop-oneの最小 +0.037、見える差） | +0.046 ± 0.008 dB（9点、正 9、drop-oneの最小 +0.040、見える差） | -3.03% / -6.65% / -7.29% | +0.047 |
| OSD vs O0（seed 0） | -0.039 ± 0.060 dB（9点、正 5、drop-oneの最小 -0.053） | +0.022 ± 0.007 dB（9点、正 8、drop-oneの最小 +0.018、見える差） | -2.57% / -6.90% / -7.42% | +0.033 |
| GDb vs O0（seed 0） | +0.020 ± 0.059 dB（9点、正 7、drop-oneの最小 +0.004） | +0.038 ± 0.039 dB（9点、正 7、drop-oneの最小 +0.025） | -7.15% / -7.55% / -7.60% | +0.070 |
| GMb vs O0（seed 0） | +0.057 ± 0.018 dB（9点、正 8、drop-oneの最小 +0.044、見える差） | +0.073 ± 0.021 dB（9点、正 8、drop-oneの最小 +0.060、見える差） | -3.72% / -6.27% / -6.63% | +0.062 |

R3：同じ系のseed 1 vs seed 0の、同じサイズでの差のRMS dB（kはseed 0の、同じ段の曲線）：

| 系 | 30,000回 | Aの後 |
|---|---|---|
| O3 | 0.225（9点） | 0.084（9点） |
| P | 0.199（9点） | 0.185（9点） |
| PD | 0.109（9点） | 0.047（9点） |
| GM | 0.069（9点） | 0.022（9点） |
| GD | 0.065（9点） | 0.020（9点） |
| GDN | 0.127（9点） | 0.071（9点） |
| G | 0.594（9点） | 0.098（9点） |
| OD | 0.065（9点） | 0.063（9点） |
| OS | 0.127（9点） | 0.048（9点） |
| OSD | 0.226（9点） | 0.034（9点） |
| GDb | 0.127（9点） | 0.095（9点） |
| GMb | 0.111（9点） | 0.034（9点） |

R4：Aの後 − 30,000回の、streamごとのバイト（出発点の平均、KB）：

| 系 | feat | offset | gaussian_scaling | position_scaling | anchor_latent | offset_mask | geom | entropy_model | ファイル全体 |
|---|---|---|---|---|---|---|---|---|---|
| O3 | +45.3 | +6.6 | +2.0 | +1.4 | +5.8 | +0.0 | +0.0 | +0.0 | +61.1 |
| P | +43.9 | +6.8 | +2.9 | +1.3 | +1.7 | +0.0 | +0.0 | +0.0 | +56.6 |
| PD | +45.1 | +6.4 | +3.8 | +1.4 | +1.5 | +0.0 | +0.0 | +0.0 | +58.3 |
| GM | +44.9 | +7.4 | +2.7 | +1.0 | +5.8 | +0.0 | +0.0 | +0.0 | +61.8 |
| GD | +45.7 | +7.1 | +1.9 | +1.1 | +6.1 | +0.0 | +0.0 | +0.0 | +61.9 |
| GDN | +45.8 | +7.7 | +1.6 | +1.3 | +6.0 | +0.0 | +0.0 | +0.0 | +62.6 |
| G | +47.7 | +6.9 | +3.0 | +1.2 | +6.9 | +0.0 | +0.0 | +0.0 | +65.7 |
| OD | +45.8 | +7.2 | +3.1 | +1.3 | +6.1 | +0.0 | +0.0 | +0.0 | +63.4 |
| O0 | +45.3 | +6.1 | +2.5 | +1.1 | +5.5 | +0.0 | +0.0 | +0.0 | +60.5 |
| OS | +44.8 | +6.4 | +1.8 | +1.3 | +2.5 | +0.0 | +0.0 | +0.0 | +56.7 |
| OSD | +40.9 | +6.9 | +2.8 | +1.2 | +2.5 | +0.0 | +0.0 | +0.0 | +54.2 |
| GDb | +41.2 | +7.5 | +1.9 | +1.2 | +5.7 | +0.0 | +0.0 | +0.0 | +57.4 |
| GMb | +44.5 | +7.5 | +2.8 | +1.0 | +5.7 | +0.0 | +0.0 | +0.0 | +61.4 |

O3の確認：この実験のO3 vs E052のA（途中の評価のあり・なしだけが違う）の、同じサイズでの差のRMS：0.013（18点）

<!-- results:end -->
