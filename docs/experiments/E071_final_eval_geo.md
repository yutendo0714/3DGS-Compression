# E071：最終の評価（テーマの線、COSAの上）— 取っておいた10シーンで、共有の幾何の符号器（GD）をAの段の後で確かめる

- 作成：2026-12-11 20:28（目的・仮説・判定基準・分岐は、実装と実行の前に固定） / 状態：事前登録
- 位置付け：
  - [E051](E051_pretrain_seed.md)の事前の分岐による実験である。
    - H51は成立し、H51-Nは不成立だった（12-09）。分岐は「BD-rateの規則では再現したが、2 seedの揺れからは分けきれない。最終の評価の点の多さで分け、その事前登録には、seedの揺れを踏まえた基準を入れる」。
    - H51-Pは、どちらの組でも差が見えなかった（12-11）。そこで、学ぶ段は系ごとに1回だけ回す。ここではGD6（[E047](E047_geo_context.md)の学ぶ段、seed 0）を使う。
  - これまでの数字（開発用の3シーン：counter・kitchen・bonsai。dBは同じサイズでの差）：
    - 30,000回：
      - GD vs O3は、BD-rate −3.73%、18点で+0.052 ± 0.032 dB（E047）。
      - GDb vs O3は、BD-rate −5.49%、+0.017 ± 0.046 dB（E051）。
    - Aの段（学習率を下げきる2,500回）の後（[E053](E053_anneal_all_arms.md)）：
      - GD vs O3は、+0.030 ± 0.011 dB（18点、見える差）。シーンごとの平均は、counter +0.040、kitchen +0.025、bonsai +0.025 dB。
      - GD vs O0は、+0.079 ± 0.020 dB（seed 0の9点）。
    - 辞書あり・なし（GD vs GM）は、30,000回でもAの後でも分けて見えない。
      - 2つの学ぶ段をまとめた36点で、+0.001 ± 0.015 dB（E051）。
      - Aの後は、−0.004 ± 0.005 dB（E053）。
      - そのため、系はGDだけにする（H51・H47の比べの系）。GMは入れない。
  - [E054](E054_anneal_recipe.md)の規則（H54成立）により、手順は「codec30k ＋ Aの段」で、比べる相手もAの後で比べる。
  - 取っておいた10シーン（[研究計画](../RESEARCH_PLAN.md)の評価の分け方、事前に固定）を使う。
    - 新テーマの開発には一度も使っていない。GD6は、DL3DVの6シーンで学んだ。
    - Orbit-T（O3）は、このうち4シーン（playroom：E011・E012、room・garden・drjohnson：E013）で開発した。GD vs O3では、両方の系がOrbit-Tを含むので、この重なりは比べの両側に入る。
  - [E068](E068_final_evaluation.md)（O3 ＋ A ＋ 学習を変えない容器の最終の評価）は、同じ10シーンを使う。テーマの外なので、12-07から一時停止している。E068の事前登録は変えない。この実験のrunは、この実験の出力に置く。

## 方法

### シーン・レート・seed

| データセット | シーン | λ |
|---|---|---|
| mipnerf360 | bicycle・flowers・stump・treehill・room・garden | 0.0006・0.002・0.008 |
| tandt | train・truck | 0.001・0.004・0.016 |
| deep_blending | playroom・drjohnson | 0.001・0.004・0.016 |

- 符号化のseedは0と1で、合わせて60点（10シーン × 3λ × 2 seed）になる。
- Scaffold-GSの段は、これまでと同じく、シーンごとの公式の15K（`outputs/scaffold15k`）を共有する。同じseedの点どうしは、Scaffold-GSの段と符号化の段の初期値が同じである。
- 設定は、データセットごとの`codec30k`。

### 系とrun

| 系 | 中身 | 30,000回のrun |
|---|---|---|
| GD | O3 ＋ 共有の幾何の符号器と辞書（GD6。固定、送らない） | **新規60本**（E071） |
| O3 | Orbit-T（回転 ＋ チャネル別ステップ） | seed 0：E023（6シーン）、E013（room・garden・drjohnson）、E011（playroom）。seed 1：E013・E012（4シーン）。**新規18本**（E071：bicycle・flowers・stump・treehill・train・truckのseed 1） |

- GDは、E047のGDと同じ形とフラグで回す。
  - `--variant orbit_geo`、`model.orbit_rotation=true model.orbit_channel_steps=true model.geo_width=32 model.geo_scales=5 model.geo_dict_entries=128 model.geo_dict_dim=32 model.geo_dict_hidden=64 model.shared_prior=outputs/E047/pretrain/gd6/shared_prior.pt train.seed=<s>`。
  - モデルのコードは変えない。`cosa_orbit_geo`の最後の変更は11-27（E049のGDNを足した）で、GDの経路はE051（12-07〜12-11）と同じである。
- O3の新規のrunは、E023・E039と同じ手順で回す（`--variant orbit`、`model.orbit_rotation=true model.orbit_channel_steps=true train.seed=1`）。
- O0は、新しく回さない。記述のために、既存のO0の30,000回（公式のまま。seed 0は10シーン、seed 1は4シーン）と比べる。

### Aの段（120本）

- GDとO3の120本すべてに、E053と同じAの段を当てる。
  - `gsclab.anneal_run`：2,500回、学習率をどの群も1/100まで指数で下げる、Adamを引き継ぐ、seedはそのまま、途中の評価なし。
- 実bitstreamに符号化し、復号して、テスト視点で評価する。
- 確かめること：
  - 台帳（成分の合計が`scene.bin`の実バイトと一致）。
  - `decode_check`（maskも一致）。
  - GDでは、30,000回とAの後の両方で、共有の送らない部分がGD6の値のままであること。
- 出力：`outputs/E071/<データセット>/<シーン>/<runの名前>`。Aの段は、名前の後に`_anneal`を付ける。

### 指標と比べ

- サイズは実バイト（`len(scene.bin)`。台帳の成分の和と一致すること）。画質は、テスト視点のPSNR・SSIM・LPIPS（COSAの`evaluate_views`。テスト視点の取り方は、データセットごとに公式のまま）。
- 平均の曲線：データセットごとに、そのシーン × 2 seedの、λごとの平均（サイズと指標）。BD-rate（PSNR・SSIM・LPIPS、PCHIP、共通区間）とBD-PSNR。
- 同じサイズでの差：同じシーン・λ・seedの点の組ごとに、d = (PSNR_test − PSNR_ref) − k · ln(サイズ_test / サイズ_ref)。kは、比べる相手の同じ段の、同じシーン・seedの曲線の、その点での局所の傾き（[`two_seeds.slopes`](../../src/gsclab/analysis/two_seeds.py)）。
- シーンの平均：シーンごとに、6点（3λ × 2 seed）のdの平均。
  - 同じシーンの6点は、同じScaffold-GSの段とテスト視点を共有するので、独立ではない。
  - 取っておいたシーンへの持ち越しを問うので、揺れの単位はシーンにする。60点を独立として数えるSEは、小さめに出る（E051の「対応のある比べ」に書いた限界）。

## 仮説と判定基準（事前に固定）

- **H71**（共有の幾何の符号器の得は、取っておいたシーンでも見える）：GD ＋ A vs O3 ＋ Aで、次の3つの条件をすべて満たす。
  - **N（揺れを踏まえた差）**：次の3つをすべて満たす。
    1. 10シーンの平均の平均 > 2 SE（SEは10シーンの平均の標準誤差）。
    2. どの1シーンを除いても、残る9シーンの平均の平均 > 0。
    3. どの1点を除いても、残る59点のdの平均 > 0。
  - **B（データセットごとの向き）**：3つのデータセットのそれぞれで、平均の曲線のBD-rateが、PSNR < 0、SSIM ≤ 0、LPIPS ≤ 0。
  - **C（確認）**：GD ＋ AとO3 ＋ Aの120本すべてで、台帳と`decode_check`が通る。GDの60本では、共有の部分の確かめも通る。
- 判定は、120本が揃った時点で行う。外れ値は除外しない。止まったrunは、同じ設定で回し直す（設定は変えない）。

判定（事前に固定。NとBのすべての組み合わせ。Cが通ったとき）：

| N | B | 記録すること |
|---|---|---|
| 成立 | 成立 | **H71成立**。「共有の幾何の符号器（DL3DVの6シーンで学んだもの）の得は、取っておいた10シーンでも、揺れから分けて見え、3つのデータセットで向きがそろう」 |
| 成立 | 不成立 | 「全体では揺れから分けて見えるが、データセット（どれ）・指標（どれ）で向きがそろわない」。そろわないところと、その大きさを書く |
| 不成立 | 成立 | 「BD-rateの向きはそろうが、揺れからは分けきれない」（H51・H51-Dと同じ形）。Nのどの条件が通らなかったかを書く |
| 不成立 | 不成立 | 「取っておいたシーンでは、共有の幾何の符号器の得は見えない」 |

- Cが通らないときは、H71は不成立とし、通らなかったrunと理由を書く。
  - 確かめの道具の不具合なら、直して確かめだけをやり直す。方法も判定の基準も変えない。
  - 符号器・復号器の不具合なら、その事実を書き、直したrunでの判定は別のノートで事前登録してから行う。

記述（判定に使わない）：

- 60点の対応のある比べ（平均 ± SE、t、正の点の数、drop-oneの最小。これまでの実験と同じ形）。BD-PSNR。データセットごと・λごと・シーンごとの値。
- 30,000回どうしの同じ比べ（GD vs O3）。Aの得（GD ＋ A vs GD、O3 ＋ A vs O3）。
- seedの揺れ（同じ系のseed 1 vs seed 0）。
- GD ＋ A vs O0（既存のO0の30,000回、公式の手順のまま。seed 0の30点と、seed 1の12点）。Orbit-Tを開発した4シーンと、残りの6シーンに分けても書く。
- streamごとのバイト、latentのチャネル。
- GDの学習の時間と最大のGPUメモリ（O3と並べる）。

予想（判定に使わない）：

- 開発用の3シーンでは、Aの後のGD vs O3は+0.030 dBで、シーンごとの平均は+0.025〜+0.040 dBだった。
- 取っておいたシーンでは、得は小さくなると見る（+0.01〜+0.03 dB）。
  - E023では、Orbit-TのO0に対するPSNRの得が、取っておいた6シーンに持ち越されなかった。
  - GD6は、DL3DVの6シーンで学んだ。tandt・deep_blendingは、開発用のmipnerf360とは、カメラの配置とシーンの大きさが違う。
- シーンの平均の揺れが0.02 dBほどなら、10シーンの2 SEは約0.013 dBになる。Nは境目になりうる。Bは、tandtかdeep_blendingのどちらかで崩れうる。

## その後（事前に固定）

- これは最終の評価である。結果を見た後に、方法も判定の基準も変えない。どの結果でも、そのまま報告する。
- H71成立：共有の幾何の符号器を、テーマのCOSAの上での結果として、まとめに書く。
- 追加（2026-12-12 09:34、結果の前に足した。H71と、その基準・分岐は変えない）：学ぶ段をまたぐ確かめ（E071b）。
  - 理由：開発用の3シーン・Aの後で、同じ形の2つの学ぶ段どうしの差（−0.017〜−0.029 dB。[E053](E053_anneal_all_arms.md)の部分c）が、ここで確かめる効き目と同じ大きさだった。
  - H71が成立したとき：2つ目の学ぶ段GD6b（[E051](E051_pretrain_seed.md)で、学ぶ段のseed 1で学んだもの。`outputs/E051/pretrain/gd6b`）で、同じ60点を回す（30,000回 ＋ Aの段。O3のrunは、この実験のものをそのまま使う）。
    - **H71b**：GD6b ＋ A vs O3 ＋ Aで、H71と同じN・B・Cを満たす。
    - 記録すること：

      | H71 | H71b | 記録すること |
      |---|---|---|
      | 成立 | 成立 | 「共有の幾何の符号器の得は、取っておいた10シーンで、2つの学ぶ段のどちらでも見える」 |
      | 成立 | 不成立 | 「GD6では見えるが、GD6bでは見えない。得は、学ぶ回によって変わる」。H71の記録に、この限界を添える |

    - キューと実行の細部は、H71の判定の後に、このノートに書いてから回す。上の基準と記録は変えない。
  - H71が成立しないとき：回さない。
    - 開発用の3シーンでは、GD6のほうがGD6bより、O3との差が大きかった（Aの後で+0.030 dBと+0.001 dB）。GD6で見えない得が、GD6bで見えるとは見込まない。
    - テーマのCOSAの上の線は、上の分岐どおり閉じる。
- それ以外：テーマのCOSAの上の線は、この記録で閉じる。主な線は、FCGSの上の辞書（[E069](E069_fcgs_dictionary.md)）のまま進める。
- この後に、方法を変える実験をCOSAの上で行うときは、新しく取っておくシーンを先に決めてから行う（E068と同じ）。

## 実行

- 実装（判定基準の後）：
  - `gsclab.analysis.final_geo`：ジョブの一覧（新規の30,000回、Aの段）と、このノートの結果の欄（H71と記述）。
  - キュー：`scripts/train/queue_E071.sh`（tmux `e071`）。
  - 試運転：`scripts/train/trial_E071.sh`。
- 試運転（判定に使わない。結果の数値は見ない。出力は消す）：
  - 2026-12-08の教訓（試しは、jobのすべての段を、本番の大きさで、本番の上限の下で通す）に従う。
  - GDを、bicycle（取っておいたシーンで最大。O3の最大のGPUメモリが11.9 GiB）のλ0.0006・seed 0で回す。本番の解像度で、600回まで学ぶ。上限は本番の取り分にする。
    - 600回では最後の剪定がないので、符号化・復号・評価は、本番より多いanchorで行う。そのため、メモリの確かめとしては厳しめになる。
  - 同じ形で、tandtのtrainとdeep_blendingのplayroom（λ最大・seed 0）も回す。データの読み込みと、GDの記述子が、このデータセットで動くことを確かめる。
  - bicycleの試しのrunに、Aの段を20回だけ当てる（本番の解像度、本番の上限）。
  - それぞれで、台帳・`decode_check`・共有の部分の確かめが通ることと、最大のGPUメモリを確かめる。
- キュー：
  - 順番は、試運転 → 既存のO3のrun（42本）のAの段 → 新規の30,000回（GD 60本、O3 18本）→ そのAの段。
  - 段の中は、GPUの取り分の小さい順にする。同じ取り分の中は、データセット・シーン・λ・seedの順。E068で、最初のjobの大きな取り分がほかのjobを待たせた教訓による。
  - 1本ずつ回す。`gsclab.gpuroom`で空きを確かめ、`GSCLAB_GPU_FRACTION`で上限を掛ける。止まったjobは、1.5 GB多くして1回だけやり直す。
- GPUの取り分：
  - O3の30,000回は、E023の取り分（bicycle 15.5、flowers 12.0、stump 10.8、treehill 12.0、train 5.0、truck 7.5 GB）。
  - GDは、O3の取り分に1 GB足す。開発用のシーンでは、GDの最大のGPUメモリはO3より0.35 GiB多かった（bonsai：6.70 vs 6.34 GiB）。
  - Aの段は、E068と同じ取り分（30,000回の取り分 ＋ 1 GB。room 8.0、garden 14.0、playroom 6.0、drjohnson 6.5 GB）。GDのAの段は、さらに1 GB足す。
- GPUの順番（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)）：E070の後、E068（一時停止）とE046の前。E068の順番と同じ理由（最終の評価を、学ぶ段を増やす実験より先に置く）による。
- 見込みの時間（1本ずつ）：
  - 新規の30,000回78本：E023の同じシーンの時間（1.8〜4.4時間）から、約250時間。
  - Aの段120本：約50時間。
  - 合わせて約300時間（12〜13日）。ほかのキューとGPUを分け合うと、さらに延びる。

## 経過

- 2026-12-11 20:28、事前登録した。
- 20:55、実装した（判定基準・分岐は変えていない）。
  - [`gsclab.analysis.final_geo`](../../src/gsclab/analysis/final_geo.py)：ジョブの一覧と結果の欄。Nの3条件、Bのデータセットごとの向き、Cの確かめ（台帳を`len(scene.bin)`と照らす、runに残した`decode_check.txt`と`shared_check.txt`）を、自動で当てはめる。
  - テスト：
    - 120点が、それぞれ別の30,000回のrunとAの段に対応すること（新規は78本。GDはGD6とE047のフラグ）。
    - Nの規則（1シーンだけが大きいとき、1点だけが大きいときは成り立たない）。
    - jobの順（取り分の小さい順）。
    - どれも通った。
  - 試運転：[`trial_E071.sh`](../../scripts/train/trial_E071.sh)。キュー：[`queue_E071.sh`](../../scripts/train/queue_E071.sh)。GPUの順番の表に、E070の後として入れた。
- 20:55:23、キュー（tmux `e071`）を始めた。
  - 最初は試運転で、bicycleのGD（16.5 GB）の空きを待っている。
  - 順番が上のキュー（E053のpart c、E069、E042、E070）が取り分を持っている。そのため、試運転は、E042とE070のキューが終わる（1日ほど）まで入らない見込みである。
- 21:00、試運転とjobの順を改めた。キューは20:59に止め、21:01:15に入れ直した。止めたとき、jobは1本も始まっていなかった。判定の量・基準・系・runの設定は変えていない。
  - E069に2つ目のキュー（e069p）を足したので、E069の2本で4 GB × 2 = 8 GBを使う。
  - そのため、bicycleの16.5 GB（Aの段は17.5 GB）の空きは、E069のrunが終わるまで開かない。試運転はすべてのjobの前にあるので、E071全体が数日止まってしまう。
  - 試運転：bicycleを外した。
    - 残すのは、開発でGDを一度も回していない2つのデータセット（tandtのtrain、deep_blendingのplayroom）の本番の大きさの試しと、trainの試しのrunから続けるAの段（20回、GDのAの段の取り分7.0 GB）である。
    - 大きなシーンの取り分は、O3の最大のGPUメモリにGDの分の余裕を足したもの（上の「GPUの取り分」）で、キューのやり直し（1.5 GB多く）が後ろにある。
  - jobの順：取り分の小さい組から段ごとに回す（9.5 GB以下 → 13.5 GB以下 → 残り）。
    - それぞれの組で、Aの段（既存のrun）→ 新規の30,000回 → そのAの段の順にする。
    - E069が8 GBを持っているあいだも、小さいシーンから進められる。
- 2026-12-12 03:46、結果の前に、読み方の限界を書いておく（判定の量・基準・分岐は変えない）。
  - E071は、共有のブロックを学ぶ段を1回だけ（GD6、seed 0）使う。学ぶ段のseedによる揺れは、E071の結果に含まれない。
  - 開発用の3シーン・Aの後（[E053](E053_anneal_all_arms.md)の部分c、12-12 03:44）では、もう1つの学ぶ段（GDb、seed 1）に変えると、O3との対応のある差が+0.030 ± 0.011 dBから+0.001 ± 0.022 dBに変わった。
    - 変わった分は、主に3点の崩れから来ている。崩れは30,000回で起き、Aの後も残った。
    - BD-rateでは、2つの学ぶ段は同じくらいだった（GD −2.78%、GDb −3.13%。PSNR）。
  - この変わり方は、E071が確かめる効き目の見込み（+0.01〜+0.03 dB）と同じくらいの大きさである。
  - そのため、結論は「GD6という1つの学ぶ段で、こうだった」と書く。学ぶ段をまたいだ主張（「GDという方法は」）にはしない。
  - どちらの分岐でも、この限界を結論に添える。
- 2026-12-12 09:30、結果の前に、03:46の限界に数字を足す（判定の量・基準・分岐は変えない）。E071のrunは、まだ1本も終わっていない（試運転も、GPUの空きを待っている）。
  - [E053](E053_anneal_all_arms.md)の部分cの36本（GDb・GMb）が、09:24にそろった。開発用の3シーン・Aの後で、同じ形の2つの学ぶ段どうしの差（seed 1 − seed 0）は：
    - GDb vs GD：−0.029 ± 0.015 dB（2 SE 0.029 dB）。GMb vs GM：−0.017 ± 0.008 dB（2 SE 0.016 dB）。2つをまとめた36点：−0.023 ± 0.008 dB。
    - O3との差は、GD +0.030 ± 0.011 → GDb +0.001 ± 0.022 dB、GM +0.034 ± 0.013 → GMb +0.017 ± 0.014 dB。seed 1の学ぶ段では、どちらの形もO3との差が見える差にならない。
  - 学ぶ段どうしの差（約0.02〜0.03 dB）は、E071が確かめる効き目の見込み（+0.01〜+0.03 dB）と同じ大きさである。
  - 03:46に書いたとおり、結論は「GD6という1つの学ぶ段で、こうだった」と書く。H71が成立しても、学ぶ段をまたいだ主張にはしない。その理由として、この数字を結論に添える。
- 2026-12-12 09:34、結果の前に、「その後」に学ぶ段をまたぐ確かめ（E071b、H71が成立したときだけ回す）を足した。H71と、その基準・分岐は変えない。E071のrunは、まだ1本も終わっていない。
- 2026-12-13 09:08、試運転が09:06:26に通った（E042の段階Bが08:44に終わって空いた枠で、08:45から回った）。判定には使わない。
  - 3つとも、台帳の合計 = `len(scene.bin)`、`decode_check`（すべて半ステップ以内、maskは一致）、共有の12のテンソルがGD6と同じであること、を通った。

    | 試し | 中身 | 最大のGPUメモリ（確保、GiB） | 取り分 |
    |---|---|---|---|
    | train_gd | tandtのtrain、GD、本番の大きさで600回 | 3.11 | 6.0 GB |
    | playroom_gd | deep_blendingのplayroom、GD、本番の大きさで600回 | 2.90 | 6.0 GB |
    | train_gd_A20 | train_gdから続けるAの段（20回） | 2.81 | 7.0 GB |

  - キューは、9.5 GB以下の組に進み、最初のjob（O3のAの段、tandtのtrain・λ0.001・seed 0、6.0 GB）を09:07:09に始めた。
- 2026-12-13 11:04、O3のAの段が6本終わった（tandtのtrainの3本、deep_blendingのplayroomの3本。10:47までに）。判定には使わない。
  - 1本15〜18分。止まったjobはない。
  - 6本とも、台帳の合計 = `len(scene.bin)` と `decode_check` を通った（結果の欄の「確認」）。
  - 7本目（playroom・λ0.004・seed 1）が10:47:45に始まった。
- 2026-12-14 16:01、9.5 GB以下の組のAの段（既存のO3のrun 24本：tandtのtrain 3、truck 3、playroom 6、drjohnson 6、roomの6）が12:45:20までに終わった。新規の30,000回の1本目（O3、tandtのtrain・λ0.001・seed 1、5.0 GB）も、13:07:27から15:23:12まで回って終わった（2時間16分）。判定には使わない。
  - Aの段は1本11〜21分。止まったjobはない。24本とも、台帳の合計 = `len(scene.bin)` と `decode_check` を通った（結果の欄の「確認」）。
  - 2026-12-13 12:31から12-14 09:02まで、jobは入らなかった。順番が前のキューが、取り分を埋めていた。
  - いまは、新規の30,000回の2本目（5.0 GB）が空きを待っている。順番が前のE069（4 GB）、E074の2本（4 GBずつ）、E073（6.0 GB）で18 GBが埋まっているので、21.5 GBの取り分に入らない。

## 結論

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.final_geo` が自動生成）

runの数：新規の30,000回 1/78、Aの段 24/120

| データセット | シーン | λ | seed | O3（30k）PSNR / B | GD（30k） | O3 ＋ A | GD ＋ A | d（GD ＋ A − O3 ＋ A） | 確認（O3 ＋ A / GD ＋ A） | W&B（O3 ＋ A / GD ＋ A） |
|---|---|---|---|---|---|---|---|---|---|---|
| mipnerf360 | room | 0.0006 | 0 | 32.210 / 3,956,703 | — | 32.600 / 4,033,067 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/f4vok9c5) / — |
| mipnerf360 | room | 0.0006 | 1 | 32.217 / 3,964,255 | — | 32.615 / 4,026,866 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/uy3ngerb) / — |
| mipnerf360 | room | 0.002 | 0 | 31.858 / 2,006,756 | — | 32.212 / 2,037,587 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/b5gifz9y) / — |
| mipnerf360 | room | 0.002 | 1 | 31.812 / 2,013,967 | — | 32.232 / 2,038,407 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/dc52ai25) / — |
| mipnerf360 | room | 0.008 | 0 | 30.885 / 744,081 | — | 31.150 / 750,040 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1ufwuzk0) / — |
| mipnerf360 | room | 0.008 | 1 | 30.887 / 737,784 | — | 31.193 / 747,840 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kr5j2djv) / — |
| tandt | train | 0.001 | 0 | 22.672 / 4,828,540 | — | 23.318 / 4,904,569 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ihhn5kao) / — |
| tandt | train | 0.004 | 0 | 22.604 / 2,580,306 | — | 23.012 / 2,656,127 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/10lg7w8x) / — |
| tandt | train | 0.016 | 0 | 22.133 / 1,019,488 | — | 22.514 / 1,036,344 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/brxmv3u0) / — |
| tandt | truck | 0.001 | 0 | 26.172 / 5,201,195 | — | 26.417 / 5,332,419 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qivtm1wz) / — |
| tandt | truck | 0.004 | 0 | 25.803 / 2,344,836 | — | 26.065 / 2,389,713 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/v5h8sren) / — |
| tandt | truck | 0.016 | 0 | 24.916 / 858,235 | — | 25.129 / 865,507 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/k6ql4boo) / — |
| deep_blending | playroom | 0.001 | 0 | 31.199 / 2,884,974 | — | 31.518 / 2,954,267 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ebkkrwx0) / — |
| deep_blending | playroom | 0.001 | 1 | 31.212 / 2,886,647 | — | 31.523 / 2,957,534 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/cbwd1nc7) / — |
| deep_blending | playroom | 0.004 | 0 | 31.075 / 1,326,160 | — | 31.322 / 1,345,928 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ddrf46m1) / — |
| deep_blending | playroom | 0.004 | 1 | 30.943 / 1,319,697 | — | 31.254 / 1,334,683 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/n36vixe9) / — |
| deep_blending | playroom | 0.016 | 0 | 30.156 / 556,411 | — | 30.429 / 558,591 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/a8s9hi05) / — |
| deep_blending | playroom | 0.016 | 1 | 30.118 / 543,522 | — | 30.415 / 549,648 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/xsyiv6ga) / — |
| deep_blending | drjohnson | 0.001 | 0 | 29.978 / 3,546,916 | — | 30.242 / 3,612,016 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7dimx62k) / — |
| deep_blending | drjohnson | 0.001 | 1 | 29.905 / 3,579,515 | — | 30.183 / 3,663,995 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2thl92gu) / — |
| deep_blending | drjohnson | 0.004 | 0 | 29.715 / 1,637,920 | — | 29.898 / 1,661,631 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tt95qe82) / — |
| deep_blending | drjohnson | 0.004 | 1 | 29.607 / 1,604,561 | — | 29.848 / 1,639,649 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5uthshk4) / — |
| deep_blending | drjohnson | 0.016 | 0 | 28.948 / 653,721 | — | 29.109 / 658,419 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/h0iv14fu) / — |
| deep_blending | drjohnson | 0.016 | 1 | 28.931 / 657,472 | — | 29.166 / 663,017 | — | — | OK / — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/l7jajtr4) / — |

- 判定：120本のAの段が揃ってから。
<!-- results:end -->
