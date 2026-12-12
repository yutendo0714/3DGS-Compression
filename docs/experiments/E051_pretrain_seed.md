# E051：共有の幾何の符号器を、別のseedでもう一度学ぶ — H47の再現と、学ぶ段どうしの揺れ（GDb・GMb、2 seed）

- 作成：2026-11-29 19:06（目的・仮説・判定基準は結果を見る前に固定） / 状態：完了（H51は成立、H51-Nは不成立：2026-12-09に判定。H51-Dは成立、H51-DNは不成立、H51-PはGD・GMのどちらでも差が見えない：2026-12-11に判定）
- 位置付け：
  - [RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §7の候補9 (ii)（学ぶ段どうしの揺れ）。新テーマで初めて成立した[E047](E047_geo_context.md)のH47（GD vs O3）が、学ぶ段の1回の当たりではないかを確かめる。
  - これまでの共有の部品の実験（E041・E045・E046・E047・E049）は、どれも学ぶ段をseed 0の1回だけ回した。2つのseedは、符号化の段だけを変える。学ぶ段どうしの揺れは、一度も測っていない。
  - E047の数字（2 seedの平均曲線。強さの記述は判定のあとで測った）：
    - H47（GD vs O3）：PSNRのBD-rate −3.73%、BD-PSNR +0.050 dB。18点の対応のある比べで+0.052 ± 0.032 dB（O3の崩れた1点を除くと+0.022 ± 0.012 dB）。
    - GM vs O3：−0.89%、BD-PSNR +0.024 dB、対応のある比べ+0.042 ± 0.036 dB。
    - H47-D（GD vs GM）：−2.86%（成立）、BD-PSNR +0.026 dB、対応のある比べ+0.010 ± 0.011 dB。
    - GDの辞書は、学ぶ段の6シーンでも開発用の18本でも、1つの項目に潰れた。GDとGMの違いは、潰れた辞書の枝（anchorによらない1つのベクトル）と、学ぶ段の違い（初期値と、学ぶ順の乱数）である。
    - 符号化の段のseedだけの差（O3のseed 1 vs seed 0）が、BD-PSNRで+0.032 dBある。
  - そのため、H47-D・[E049](E049_geo_dict_norm.md)のH49-D（GDN vs GM）・[E046](E046_more_scenes.md)のH46-S（PD24 vs PD6）とH46-D（PD24 vs P24）は、どれも「学ぶ段1回どうし」の比べで、測っていない揺れを含む。この実験で、その大きさを測る。
- 開発用のシーン：counter・kitchen・bonsai（§7）。2 seed（0・1、§6）。

## 方法

### 共有の部品を学ぶ（[`gsclab.models.cosa_geo_pretrain`](../../src/gsclab/models/cosa_geo_pretrain.py)、GD6b・GM6b）

- E047のGD6・GM6と同じ（E041のDL3DVの6シーンと、その公式のScaffold-GS 15K、同じλの割り当て、30,000回、Orbit-T、記述子5個 × 5スケール、幾何の符号器の幅32。GDは辞書128 × 32、FFNの幅64）。
- 違いは、学ぶ段のseedだけ：`train.seed=1`（E047は`train.seed=0`）。
  - 学ぶ段は、各シーンのモデルと共有のブロックを作る前と、学ぶ繰り返しの前に、`set_seed(cfg.train.seed)`を呼ぶ。seedを変えると、共有のブロックと各シーンの部品の初期値と、学ぶ視点の順が変わる。
  - モデルのコードは変えない（E047と同じモジュール、同じフラグ）。

### 系

| 系 | 中身 | run |
|---|---|---|
| O3 | Orbit-T（シーンごとの確率モデルを送る） | E023（seed 0）、[E039](E039_o3_seed_reference.md)（seed 1） |
| GD | 共有の幾何の符号器＋辞書（GD6：学ぶ段のseed 0） | E047（2 seed） |
| GM | 共有の幾何の符号器（GM6：学ぶ段のseed 0） | E047（2 seed） |
| **GDb** | GDと同じ形で、学ぶ段のseed 1（GD6b。固定、送らない） | 新規：学ぶ段1回 ＋ 18 run |
| **GMb** | GMと同じ形で、学ぶ段のseed 1（GM6b。固定、送らない） | 新規：学ぶ段1回 ＋ 18 run |

- 開発用のrunは、E047のGD・GMと同じ形（`--variant orbit_geo`、`model.shared_prior=<学ぶ段のブロック>`、シーンごとの写像は送る）。λ = 0.002・0.008・0.0006 × 3シーン × 符号化のseed 0・1。符号化のseedは、E047と同じ値にそろえる（同じseedの点どうしは、Scaffold-GSの段と符号化の段の初期値が同じ）。
- 合わせて、形（GD・GM）× 学ぶ段のseed（0・1）× 符号化のseed（0・1）の2×2×2になる。
- 結果を見る前に決めたこと（調整しない）：学ぶ段の設定（E047と同じ、seedだけ1）、runの設定（E047と同じ）。

### 対応のある比べ（[`gsclab.analysis.two_seeds`](../../src/gsclab/analysis/two_seeds.py)の`paired`。この実験で、E047の強さの記述と同じ定義を関数にした）

- 同じシーン・λ・符号化のseedの点の組ごとに、d = (PSNR_test − PSNR_ref) − k · ln(サイズ_test / サイズ_ref)。kは、参照の系の同じシーン・同じseedの曲線の、その点での局所の傾き（dPSNR / d ln サイズ。両端は隣の区間の傾き、真ん中は両側の平均）。
- 18点の平均と標準誤差（SE）、正の点の数、1点ずつ抜いたときの平均の最小値（drop-one）。
- 同じseedの点どうし、同じシーンの点どうしは独立ではないので、SEは小さめに出る。基準は、この限界を承知のうえで固定する。

## 判定基準（事前固定）

- 指標は、E047と同じ：実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS。3シーンの平均曲線どうしのBD-rate（PCHIP、共通区間）。2 seedの平均曲線で判定する（§6）。
- **H51**（H47の再現）：GDb vs O3で、PSNRのBD-rate ≤ −1%、かつSSIM・LPIPSのBD-rate ≤ 0（H47と同じ基準）。
- **H51-N**（同じ比べの、seedの揺れを踏まえた強さ）：GDb vs O3の18点の対応のある比べで、平均 > 2 SE、かつdrop-oneの最小値 > 0。
- **H51-D**（H47-Dの再現）：GDb vs GMbで、PSNRのBD-rate ≤ −0.5%、かつSSIM・LPIPSのBD-rate ≤ 0（H47-Dと同じ基準）。あわせて**H51-DN**：GDb vs GMbの対応のある比べで、平均 > 2 SE、かつdrop-oneの最小値 > 0。
- **H51-P**（学ぶ段どうしの揺れ）：GDb vs GDと、GMb vs GMの対応のある比べ。どちらかで|平均| > 2 SEなら、「学ぶ段どうしの差は、2 seedの符号化の揺れから分けて見える」とする。
- 判定は、GDb・GMbの18 runずつが揃った時点で行う（H51・H51-NはGDbの18本で先に判定してよい）。外れ値は除外しない。

判定：

- H51とH51-Nが成立 → 「共有の幾何の符号器のO3に対する得は、別のseedで学んだ符号器でも出て、seedの揺れから分けて見える」と記録する。最終の評価（取っておいた10シーン）を設計する。
- H51が成立し、H51-Nが不成立 → 「BD-rateの規則では再現したが、2 seedの揺れからは分けきれない」と記録する。最終の評価の点の多さで分けることにし、その事前登録には、seedの揺れを踏まえた基準を入れる。
- H51が不成立 → 「H47の得は、学ぶ段の1回に依っていた」と記録する。幾何の線は、揺れの小さい学ぶ段（学ぶシーンを増やす：E046の24シーン、または複数の学ぶ段を平均する形）を先に事前登録し、形の比べはその後にする。
- H51-Pで差が見える → H47-D・H49-D・H46-S・H46-Dは、ここで測った学ぶ段どうしの差と並べて読む（それぞれの判定基準は変えず、記述を足す）。これから共有の部品どうしを比べる事前登録では、系ごとに学ぶ段を2つのseedで回す。
- H51-Pで差が見えない → 「学ぶ段どうしの差は、2 seedの符号化の揺れの中にある」と、その大きさとともに記録する。系ごとに学ぶ段1回の比べを、これまでどおり使う。
- H51-DとH51-DNが成立 → 潰れた辞書の枝にも、学ぶ段のseedによらない効き目がある（anchorによらないベクトルが、学ぶ途中の働きを変える）と記録し、E049のGDN vs GMは、その上で読む。H51-Dが不成立 → H47-Dの差は、学ぶ段どうしの差だったと記録する。

記述（判定に使わない）：

- すべての比べのBD-PSNR（2 seedの平均曲線、seedごと、シーンごと）と、対応のある比べ。
- 符号化のseedだけの差（O3・GD・GMのseed 1 vs seed 0）を、揺れの目安として並べる。
- 形の効き目を、2つの学ぶ段でまとめたもの：GDとGDbの平均曲線 vs GMとGMbの平均曲線。
- 学ぶ段：時間、最大のGPUメモリ、6シーンの結果（GD6・GM6と並べる）、GD6bの辞書の使われ方（[`dict_usage`](../../src/gsclab/probes/dict_usage.py)。また潰れるか）、共有のブロックのパラメタが、seed 0のブロックからどれだけ離れたか（seedが効いたことの確かめ）。
- 開発用のrun：streamごとのバイト、latentのチャネル、GDbの辞書の使われ方。

## 実行

- 試運転（判定に使わない）：`scripts/train/trial_E051.sh`。解像度1/4・600回で、次を回す。
  - GDの形の共有のブロックを、`train.seed=1`で、DL3DVの2シーン（E041の試運転のScaffold-GS）で学ぶ。E047の試運転のブロック（seed 0の既定）と、パラメタが違うことを確かめる（同じなら止める：seedが効いていない）。
  - counterの開発用のrun（そのブロックを固定し、送らない）。
  - 台帳（成分の合計が`scene.bin`の実バイトと一致）と`decode_check`を確かめる。
- キューは2つに分ける（`scripts/train/run_E051.sh`を読み込む）。
  - tmux `e051a`、`queue_E051a.sh`：試運転 → GD6bの学ぶ段 → 6シーンの台帳と`decode_check`と辞書の使われ方 → GDbの18 run。
  - tmux `e051b`、`queue_E051b.sh`：試運転が通るまで、GPUを求めずに待つ → GM6bの学ぶ段 → 6シーンの台帳と`decode_check` → GMbの18 run。
  - runの順：seed 0の9 run（λ0.002・0.008・0.0006 × counter・kitchen・bonsai）→ seed 1の9 run。
- GPUの予約：試運転6 GB。学ぶ段7.0 GB（落ちたら9.0 GB）。開発用のrunはE047と同じ（counter 7.8・kitchen 9.0・bonsai 9.6 GB、落ちたら1.5 GB足す）。`dict_usage`は1.5 GB。
- GPUの順番（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)）：E043のpart cの後、E046の前。E046の学ぶ段（24シーン、各約42時間の見込み）は、学ぶ段1回どうしの比べなので、その前に揺れの大きさを知っておく。
- 集計：`gsclab.analysis.pretrain_seed`（キューが各runの後に更新する）。GDb・GMbのrunの場所は、[`two_seeds`](../../src/gsclab/analysis/two_seeds.py)に登録する。

## 経過

- 2026-11-29 19:06、事前登録した。
- 19:1x、モデルの外の部品を用意した（コミット52c59a8）。
  - 対応のある比べとBD-PSNRの関数（[`two_seeds`](../../src/gsclab/analysis/two_seeds.py)の`paired`・`bd_psnr`・`noise_aware`）。E047の強さの記述の数字（GD vs O3 +0.052 ± 0.032 dB、GM vs O3 +0.042 ± 0.036 dB、GD vs GM +0.010 ± 0.011 dB、BD-PSNR +0.050・+0.024・+0.026 dB、O3のseed 1 vs seed 0 +0.032 dB）を、そのまま再現した。
  - 表（[`gsclab.analysis.pretrain_seed`](../../src/gsclab/analysis/pretrain_seed.py)）、試運転（[`trial_E051.sh`](../../scripts/train/trial_E051.sh)）、キュー（[`run_E051.sh`](../../scripts/train/run_E051.sh)、`queue_E051a.sh`・`queue_E051b.sh`）。
  - キューは、`dict_usage`のprobe（1.5 GB）を、すべてのrunの後にまとめて回す。runの間に回すと、probeの空きがキューのclaimになり、順番が後ろのキューが入る（E047のpart aで7回起きた穴）。
  - テスト（`test_paired_comparison_counts_no_gain_along_the_reference_curve_and_needs_every_point_for_the_noise_rule`）：参照の曲線の上を動くだけなら差は0、上に0.1 dBずらせば0.1 dB、局所の傾きの取り方、drop-one、seedの揺れを踏まえた規則。全112件が通った。
- 19:20〜19:31、試運転を手で回し、通った（判定に使わない。tmux `e051t`、logは`logs/e051t.log`。予約は5.5 GB：その時の空きにちょうど収まる大きさ）。
  - 最大のGPUメモリ：学ぶ段（2シーン、1/4解像度、600回）は0.79 GiB確保、counterのGDbは3.88 GiB確保（4.56 GiB予約）。
  - 学ぶ段のconfigはseed 1。共有のブロックは、E047の試運転のブロック（seed 0、同じ2シーン）から、相対L2で0.897離れた（基準は0.01以上）。
  - 学ぶ段の2シーンとcounterのGDbで、台帳と`decode_check`が通った。送る確率モデルは40,592 B（GDと同じ）。
- 19:32、キューを入れた（tmux `e051a`・`e051b`）。どちらも学ぶ段（7.0 GB）で、GPUの順番（E043のpart cの後）を待つ。
- 2026-12-03 22:00:42、12-03 21:52〜21:56のどこかでマシンが再起動し、tmuxのキューがすべて止まった後にキューを入れ直したとき、上位のキュー（E037・E053）が、終わったrunの確認をやり直していてGPUの空きを求めていなかったため、part aとbの学ぶ段（GDb・GMb）が順番より先に始まった。数十秒のうちに、PIDを指定して止めた（出力は書かれていない。W&Bに、始まってすぐ止まったrunが残っている可能性がある）。E037とE053のjobが始まってから、キューを入れ直す。事前登録の中身は変えていない。
- 2026-12-07 09:15、GPUの順番どおり、part aの学ぶ段（GDb：DL3DVの6シーン、学ぶ段のseed 1）を09:14:02に始めた（7.0 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ejesruhw)）。E058のキューが09:12に終わり、空いた枠に入った。
  - [E066](E066_stack_on_gm.md)（学習を変えない符号化の容器の上でも、GMの得が残るか）の分岐で、この実験の結果を最終の方法を決めるのに使うかが決まる。この実験の判定基準は変えていない。
- 2026-12-08 05:51、part aの学ぶ段（GDb）が12-07 19:29:10に終わった（10時間15分。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ejesruhw)）。学ぶ段の6シーンとも、`decode_check`が通った（maskも一致）。
  - 続いて、開発用のGDbのrun（18本）に入った。終わった3本（λ0.002・seed 0）：

    | run | PSNR | B | anchor | 学習 | W&B |
    |---|---|---|---|---|---|
    | counter | 29.485 dB | 3,087,894 | 140,653 | 122.4分 | [ug53g741](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ug53g741) |
    | kitchen | 31.156 dB | 2,953,687 | 168,652 | 143.7分 | [wuj8d3p4](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wuj8d3p4) |
    | bonsai | 32.381 dB | 2,505,354 | 158,452 | 193.3分 | [hod4f9v5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hod4f9v5) |

  - 3本とも、台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った。
  - 4本目（counter λ0.008・seed 0）を、12-08 03:24:00に始めた（7.8 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/51m3zjhs)）。
  - 12-07 17:38から、テーマ（DCAE型の辞書・共有の知識）だけを進める方針になった。この実験は、テーマの実験（共有の幾何の符号器の学ぶ段のseedの揺れ）なので、そのまま回す。
- 2026-12-08 15:20、λ0.008・seed 0の3本が終わった（counter 06:06:41、kitchen 08:49:37、bonsai 15:16:35）：

    | run | PSNR | B | anchor | 学習 | W&B |
    |---|---|---|---|---|---|
    | counter | 28.335 dB | 1,087,311 | 68,411 | 161.1分 | [51m3zjhs](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/51m3zjhs) |
    | kitchen | 29.495 dB | 966,318 | 75,656 | 159.7分 | [bm5ttb3n](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/bm5ttb3n) |
    | bonsai | 30.538 dB | 968,512 | 76,693 | 303.4分 | [l12fr6z4](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/l12fr6z4) |

  - 3本とも、台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。
  - kitchenは06:08:24に、bonsaiは10:10:44に始めた（bonsaiは、E055のS4のrunが空けるまで待った）。bonsaiは、E069とpart bの学ぶ段とGPUを分け合い、学習に303分かかった（λ0.002は193分）。
  - 7本目（counter λ0.0006・seed 0、7.8 GB）は、15:18:30から空きを待っている。bonsaiが空けた枠に、空き待ちだった2つのprobe（FCGSの余地のprobeの4 GBと、E055のbiasを0にしたS4の1.5 GB）が先に入った。probeはGPUの順番の外で、取り分が合えば入る（gpuroomの決まり）。
  - 7本目は、15:36:23に始まった（18分待った。FCGSのprobeの設定が15:35:53に終わり、そのprobeが返した枠に入った。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/h16cl7td)）。
- 2026-12-08 19:43、7本目（counter λ0.0006・seed 0）が19:26に終わった：29.864 dB、5,575,341 B、anchor 198,491、学習224.6分（[h16cl7td](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/h16cl7td)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。
  - 同じ点のGD（seed 0）との差は、+0.005 dB・サイズ−0.16%（上の集計の表）。
  - 8本目（kitchen λ0.0006・seed 0、9.0 GB）は、19:28:20に始まった（[4h1clslk](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4h1clslk)）。
- 2026-12-09 01:18、8本目（kitchen λ0.0006・seed 0）が12-08 23:13に終わった：31.325 dB、5,928,978 B、anchor 232,196、学習218.7分（[4h1clslk](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4h1clslk)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。
  - 同じ点のGD（seed 0）との差は、−0.436 dB・サイズ−0.76%（上の集計の表）。ほかの7本の差（−0.061〜+0.040 dB）より1桁大きい。
  - 学習の最後の500回で崩れた。[E047](E047_geo_context.md)の「学習の最後の崩れ」と同じ形である（記述。判定は変えない）：
    - 25,000回（最後の剪定の直後）のテストPSNRは、GDと同じだった（31.497 vs 31.501 dB）。最後の5,000回で、GDは+0.260 dB伸び、GDbは−0.172 dB下がった。同じ点のO3（E023）・G・GM・GDN（E049）は+0.15〜+0.23 dB伸びた。
    - 学習の視点のPSNR（500回ごとの記録。符号化のseedが同じなので、記録の視点は系どうしで同じ）は、15,000〜29,500回の30点で、GDとの差が平均+0.07 dB（−0.13〜+0.25）だった。30,000回の記録だけが−0.94 dB（GD 34.36、GDb 33.43 dB）。崩れは、29,500回から30,000回の間に起きた。
    - 量子化のスケールが、最後の記録で落ちた：anchorのlatent 0.933 → 0.892、特徴 4.100 → 3.868（logで−0.045・−0.058）。予測のサイズも5.894 → 5.840 MBに下がった。GDの同じ区間は0.820 → 0.825・4.096 → 4.039。
    - テストの35視点のうち34視点で、GDより下がった（中央値−0.49 dB、最大−0.80 dB）。数視点の浮遊物ではなく、全体が下がった。SSIMは0.9214（GD 0.9277）、LPIPSは0.136（GD 0.128）。
    - [`late_training`](../../src/gsclab/analysis/late_training.py)の「最後の落ち」（最後のcoding scale ÷ 最後の剪定から後の最大、の対数。4つのstreamの和）は−0.222で、開発用の3シーンのcodec30kのrun 217本のうち、5番目に大きい。上の4本のうち3本は、すでに記録した崩れた点（E047のGとE049のGDN：どちらもcounter λ0.002・seed 0。E037のOSD：counter λ0.0006・seed 0）である。1回の記録で0.15以上の「急な落ち」には当たらない（最大は特徴の−0.058）。
    - 事前の規則どおり、外れ値として除かない。この点は、H51・H51-N（GDb vs O3）とH51-P（GDb vs GD）の18点に、そのまま入る。
    - [E053](E053_anneal_all_arms.md)の部分bは、GDb・GMbの18本が揃った時点で、Aの段（学習率を下げきる終わり方）を当てる予定である。この点の崩れがAの後に戻るかは、そこで記述として見る。
  - 9本目（bonsai λ0.0006・seed 0、9.6 GB）は、12-08 23:15:24に始まった（[fwnyp6j6](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fwnyp6j6)）。seed 0の9本の最後である。
  - part bの学ぶ段（GM6b：DL3DVの6シーン、学ぶ段のseed 1）が、01:11に終わった（12-08 10:10:43から15.0時間、そのうち学習14.8時間。E069・part aとGPUを分け合った。W&B [xh93ak53](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/xh93ak53)）。
    - 6シーンとも、台帳の成分の合計が`scene.bin`と一致し、`decode_check`も通った（maskも一致）。送る確率モデルは40,592 B（GMと同じ）。
    - 6シーンの結果（PSNR / MB）：074b6597 37.428 / 2.028、43975fac 32.067 / 1.486、6fbb0354 30.852 / 1.031、9689fea8 31.554 / 2.119、a9b62a77 30.750 / 3.146、bc292846 31.452 / 0.758。集計の表を手で更新した（01:19。共有のブロックは、GM6のseed 0のブロックから相対L2で1.453離れた：4個のテンソル。seedが効いている）。
  - part bのGMbの1本目（counter λ0.002・seed 0、7.8 GB）は、01:18:02に始まった（[w9wkmwou](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/w9wkmwou)）。
- 2026-12-09 06:23、9本目（bonsai λ0.0006・seed 0）が03:36:38に終わり、seed 0の9本がそろった：32.936 dB、4,953,600 B、anchor 238,437、学習259.6分（[fwnyp6j6](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fwnyp6j6)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。
  - 同じ点のGD（seed 0）との差は、−0.058 dB・サイズ+1.84%（上の集計の表）。特徴のstreamが+124.3 KB（+5.2%）大きく、Gaussのスケールは−21.7 KB、latentは−8.0 KB。
  - 学習の途中の形（記述。判定は変えない）：
    - 23,000回にanchorのlatentの、23,500回にGaussのスケールの量子化のスケールが、1回の記録で0.15以上落ちた（logで−0.155・−0.183。[`late_training`](../../src/gsclab/analysis/late_training.py)の「急な落ち」）。どちらも戻らなかった。最後の剪定（25,000回）より前の急な落ちは、開発用の3シーンのcodec30kのrun 220本のうち、このrunを含めて13本にある（E047のGのcounter λ0.0006の2つのseed、E049のGDNのkitchen λ0.0006・seed 1など）。
    - 25,000回のテストPSNRは32.537 dBで、同じ点のO3・G・GD・GM・GDN（32.764〜32.839 dB）より0.23〜0.30 dB低かった。最後の5,000回で+0.399 dB伸びた（220本のうち4番目に大きい。上の8本はすべてbonsai）。
    - 終わりの特徴の量子化のスケールは3.922で、GD（3.730）とほかの系（3.73〜3.83）より大きい。COSAは特徴を`round((特徴 − 平均) × スケール)`で量子化するので、量子化が細かい分、特徴のstreamが大きくなった。
    - 8本目（kitchen）の「最後の500回の崩れ」とは形が違う（最後の剪定より前に落ち、最後の5,000回で戻した）。「最後の落ち」は−0.119（同じ点のGMは−0.215）。
    - 事前の規則どおり、外れ値として除かない。
  - part bのGMbの1本目（counter λ0.002・seed 0）は、04:50:39に終わった：29.444 dB、3,082,083 B、anchor 140,841、学習211.3分（[w9wkmwou](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/w9wkmwou)）。
    - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。
    - 同じ点のGM（seed 0）との差は、−0.019 dB・サイズ−0.22%。E047のGとE049のGDNが崩れた点だが、このrunは崩れていない（「最後の落ち」−0.017、最後の5,000回で+0.055 dB）。
  - part aのseed 1の1本目（counter λ0.002・seed 1、7.8 GB）は、03:39:01に始まり、06:10:33に終わった：29.524 dB、3,076,637 B、anchor 140,619、学習150.1分（[6xhtaduq](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6xhtaduq)）。
    - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。
    - 同じ点のGD（seed 1）との差は、+0.017 dB・サイズ+0.05%。
  - part aの2本目（kitchen λ0.002・seed 1、9.0 GB）は、06:12:57に始まった（[5olhe6j8](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5olhe6j8)）。
  - part bの2本目（kitchen λ0.002・seed 0、9.0 GB）は、04:52:28から空きを待っている。
    - gpuroomは、順番が先のpart aに、その最大の取り分（bonsaiの9.6 GB）を取っておく。E069（4 GB）も順番が先である。
    - そのため、part aのrunが続くあいだ、part bの9.0 GB・9.6 GBのrunは入れない（9.6 + 4.0 + 9.0 = 22.6 > 21.5 GB）。part bのcounter（7.8 GB）なら入る。
    - 決まりのとおりなので、変えない。
  - seed 0の集計の読み方（記述。判定は、事前の規則どおり2 seedの平均曲線で行う）：
    - seed 0だけのBD-rate（PSNR）は、GDb vs O3が−7.79%、GD vs O3が−4.58%、GDb vs GDが−2.95%と出た。GDb vs GDをシーンに分けると、kitchenが−8.56%（counter −1.69%、bonsai −0.84%）。
    - kitchenの−8.56%は、8本目の崩れを損でなく得として数えている（[E037](E037_feature_slices.md)の「方法の注意」と同じ形）：
      - 崩れでGDbの最上の点が31.325 dBに下がり、比べる区間が29.495〜31.325 dBになる。GDの最上の点（31.761 dB）の近くの、GDbが大きく劣るところは、区間から外れる。
      - GDbの上の線分が急になる（0.169 dBでバイトが2倍）ので、PCHIPは真ん中の点の傾きを大きく取り、下の線分の補間を下に曲げる。
      - 測った点はほぼ同じなのに（0.966 vs 0.963 MB、2.954 vs 2.952 MB）、補間では30.3 dBでGDb 1.233 MB、GD 1.476 MB（−16%）になる。
      - 区間の91%を占める下の部分で−11.5%、上の9%で+25.6%、合わせて−8.56%。
    - H51（BD-rate）のBD-rateには、この効き方が（2 seedの平均で薄まって）入る。H51-NとH51-P（対応のある比べ）は、この点を−0.436 dBの損として数える。判定のときは、両方をこの読み方とともに書く。
- 2026-12-09 10:00、seed 1の2本目（kitchen λ0.002・seed 1）が08:27:41に終わった：31.057 dB、2,951,450 B、anchor 169,172、学習133.4分（[5olhe6j8](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5olhe6j8)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。
  - 同じ点のGD（seed 1）との差は、+0.008 dB・サイズ+0.34%。急な落ちはなく、最後の5,000回で+0.109 dB伸びた。
  - 3本目（bonsai λ0.002・seed 1、9.6 GB）は、08:30:03に始まった（[fqg70hw1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fqg70hw1)）。part bの2本目（kitchen λ0.002・seed 0、9.0 GB）は、空きを待ち続けている（上の理由）。
- 2026-12-09 13:06、seed 1の3本目と4本目が終わった。どちらも、台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。
  - 3本目（bonsai λ0.002・seed 1）は10:59:50に終わった：32.370 dB、2,510,453 B、anchor 158,497、学習148.3分（[fqg70hw1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fqg70hw1)）。
    - 同じ点のGD（seed 1）との差は、+0.022 dB・サイズ−0.02%。急な落ちはなく、最後の5,000回で+0.427 dB伸びた。
  - 4本目（counter λ0.008・seed 1）は12:47:00に終わった：28.185 dB、1,102,456 B、anchor 66,084、学習103.2分（[j1ak5u77](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/j1ak5u77)）。
    - 同じ点のGD（seed 1）との差は、−0.170 dB・サイズ+1.52%（anchorは3.1%少ない）。
    - 学習の途中、17,500回から18,000回のあいだで乱れた（記述）：
      - EMAのlossが、0.0473から0.0530に上がった。同じseedのGDでは、0.0471から0.0480だった。
      - 同じ500回のうちに、featの符号化のスケールが1.24から1.46に、Gaussianのscalingのスケールが6.47から7.34に上がった（量子化が細かくなる）。GDでは、1.28のまま、6.42から6.28だった。
    - 乱れの前後で、学習の記録（500回ごと）のPSNRを、同じseedのGDと比べた：
      - 17,500回までの36点では、差は±0.33 dB以内（平均+0.006 dB）。
      - 18,000〜24,500回では、平均−0.415 dB（最も離れて−1.36 dB）。
      - 最後の剪定の後（25,500回から）では、平均−0.158 dB。
    - testのPSNRは、20,000回の時点でGD（seed 1）より0.37 dB低かった（27.960 vs 28.329）。その後も追いつかなかった（25,000回で−0.19 dB、30,000回で−0.17 dB）。
    - 最後の剪定の後（25,500回）には、anchor_latentのスケールが落ちる。この落ちは、比べた4本（GD・GDbの各seed）すべてにある。2,500回のうちに戻らなかったのは、このrunだけである。
    - 事前の規則どおり、除かない。
  - 5本目（kitchen λ0.008・seed 1、9.0 GB）は、12:49:28に始まった（[8iwk0u4u](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8iwk0u4u)）。part bの2本目は、空きを待ち続けている。
- 2026-12-09 19:46、seed 1の5〜7本目が終わった。3本とも、台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。急な落ちはない。
  - 5本目（kitchen λ0.008・seed 1）は14:46:25に終わった：29.433 dB、962,555 B、anchor 76,021、学習115.3分（[8iwk0u4u](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8iwk0u4u)）。
    - 同じ点のGD（seed 1）との差は、−0.029 dB・サイズ−0.26%。最後の5,000回で+0.230 dB伸びた。
  - 6本目（bonsai λ0.008・seed 1）は17:11:29に終わった：30.496 dB、960,891 B、anchor 76,315、学習141.0分（[rge2gkvm](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rge2gkvm)）。
    - GD（seed 1）との差は、−0.042 dB・サイズ−0.31%。最後の5,000回で+0.296 dB伸びた。
  - 7本目（counter λ0.0006・seed 1）は18:58:28に終わった：29.931 dB、5,561,133 B、anchor 198,652、学習102.7分（[8vwtd5b3](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8vwtd5b3)）。
    - GD（seed 1）との差は、+0.075 dB・サイズ+0.05%。最後の5,000回で+0.181 dB伸びた。
  - 8本目（kitchen λ0.0006・seed 1、9.0 GB）は、19:01:00に始まった（[z2n6dla8](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/z2n6dla8)）。残りは、その後のbonsai λ0.0006・seed 1の1本。part bの2本目は、空きを待ち続けている。
- 2026-12-09 23:00、seed 1の8本目と9本目が終わり、GDbの18本がそろった。part aのキューは、辞書の使われ方の測りを済ませて、22:57:08に終わった。事前の基準で、H51とH51-Nを判定した（下の「結論」）。
  - 2本とも、台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。急な落ちはない。
  - 8本目（kitchen λ0.0006・seed 1）は20:38:28に終わった：31.625 dB、5,987,683 B、anchor 232,379、学習95.5分（[z2n6dla8](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/z2n6dla8)）。
    - 同じ点のGD（seed 1）との差は、+0.002 dB・サイズ−0.16%。
    - 最後の5,000回では伸びなかった（−0.029 dB。同じ点のGDも−0.007 dB）。
  - 9本目（bonsai λ0.0006・seed 1）は22:21:27に終わった：33.013 dB、4,869,855 B、anchor 238,123、学習98.4分（[1tgfuncr](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1tgfuncr)）。
    - GD（seed 1）との差は、−0.016 dB・サイズ−0.53%。最後の5,000回で+0.354 dB伸びた。
  - GDbの辞書の使われ方：開発用の18本すべてで、実質の項目は128のうち1.0だった。学ぶ段の6シーンも同じで、GD6と同じく1つの項目に潰れた。
  - part bの2本目（GMb・kitchen λ0.002・seed 0、9.0 GB）は、part aのキューが終わったので、次の空きの確かめで入れる見込み。
- 2026-12-10 02:18、part bの2本目（GMb・kitchen λ0.002・seed 0）が終わった。12-09 22:59:11に始まり、02:16:10に終わった。
  - 結果：31.117 dB、2,956,775 B、anchor 168,868、学習194.4分（[ruq4i7jh](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ruq4i7jh)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。
  - 急な落ちはない。最後の5,000回で+0.177 dB伸びた。
  - 同じ点のGM（seed 0）との差は、−0.034 dB・サイズ−0.35%。
    - 特徴のstreamが−10.0 KB小さい。
    - 同じ点のO3・GD・GDb・GMは、31.151〜31.180 dB・2.952〜2.967 MBにある。
  - 3本目（bonsai λ0.002・seed 0、9.6 GB）は、02:18:48に始まった（[mqv2jdmv](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mqv2jdmv)）。
    - このrunが続くあいだ、E042の段階Bの2本目（kitchen、9.0 GB）は入れない（4.0 + 9.6 + 9.0 = 22.6 > 21.5 GB）。
- 2026-12-10 04:32、part bの3本目（GMb・bonsai λ0.002・seed 0）が終わった。02:18:49に始まり、04:29:41に終わった。
  - 結果：32.316 dB、2,507,035 B、anchor 158,764、学習128.8分（[mqv2jdmv](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mqv2jdmv)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。
  - 急な落ちはない。最後の5,000回で+0.229 dB伸びた。
  - 同じ点のGM（seed 0）との差は、+0.076 dB・サイズ−0.33%。
    - 特徴のstreamは+26.3 KB、latentは−33.6 KB。
    - 同じ点のO3・GD・GDbは、32.349〜32.381 dB・2.505〜2.510 MBにある。GM（32.240 dB）は、この点で低いほうにある。
  - 4本目（counter λ0.008・seed 0、7.8 GB）は、04:32:29に始まった（[nk8zfuda](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nk8zfuda)）。
  - E042の段階Bの9.0 GBのrunは、part bのキューが終わるまで入れない。
    - gpuroomは、走っているキューの最大の取り分（part bはbonsaiの9.6 GB）を、runの合間も、小さいrunのあいだも、そのキューの分として取っておく。
    - そのため、part bが7.8 GBのrunを回していても、4.0 + 9.6 + 9.0 = 22.6 > 21.5 GBになる。
    - 決まりのとおりなので、変えない。
- 2026-12-10 05:52、part bの4本目（GMb・counter λ0.008・seed 0）が終わった。04:32:29に始まり、05:49:25に終わった。
  - 結果：28.348 dB、1,087,983 B、anchor 68,114、学習75.1分（[nk8zfuda](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nk8zfuda)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。
  - 最後の剪定の後（25,500回）に、anchor_latentのスケールが落ちて（logで−0.193）戻った。同じ点のGM・GD・GDb（seed 0）にも、同じ落ちがある。最後の5,000回で+0.157 dB伸びた。
  - 同じ点のGM（seed 0）との差は、+0.004 dB・サイズ+0.29%（特徴のstreamが+4.5 KB）。テストのPSNRは、5,000回から30,000回まで、GMと0.02 dB以内で並んだ。
  - 5本目（kitchen λ0.008・seed 0、9.0 GB）は、05:52:01に始まった（[lq2v56or](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lq2v56or)）。
- 2026-12-10 07:29、part bの5本目（GMb・kitchen λ0.008・seed 0）が07:26:33に終わった。
  - 結果：29.461 dB、972,449 B、anchor 75,857、学習92.7分（[lq2v56or](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lq2v56or)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。急な落ちはない。最後の5,000回で+0.213 dB伸びた。
  - 同じ点のGM（seed 0）との差は、−0.036 dB・サイズ+0.89%。
    - 特徴のstreamが+16.8 KB大きい。終わりの特徴の量子化のスケールが1.863で、GM（1.763）・GDb（1.760）より大きい。量子化が細かい分、特徴のbyteが増えた（12-09のbonsai λ0.0006・seed 0のGDbと同じ形）。
    - Gaussのスケールの量子化のスケールは、最後の剪定の後の最大10.429から、終わりに9.243へ下がった（「最後の落ち」−0.121。GMは−0.010）。
  - 6本目（bonsai λ0.008・seed 0、9.6 GB）は、07:29:11に始まった（[96pbsvav](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/96pbsvav)）。
- 2026-12-10 09:23、part bの6本目（GMb・bonsai λ0.008・seed 0）が09:20:05に終わった。
  - 結果：30.500 dB、965,015 B、anchor 76,370、学習109.1分（[96pbsvav](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/96pbsvav)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。
  - 最後の剪定の後（25,500回）に、anchor_latentのスケールが落ちて（logで−0.153）戻った。
  - 同じ点のGM（seed 0）との差は、−0.080 dB・サイズ+0.27%。
    - 25,000回のテストでは、GMとほぼ同じだった（30.252 vs 30.254 dB）。最後の5,000回の伸びが、GMより小さかった（+0.248 vs +0.326 dB）。
    - 量子化のスケールに、目立つ違いはない（特徴1.793、GMは1.820）。
    - 同じ点のGD・GDbは30.599・30.538 dB、O3は30.413 dB。
  - seed 0のGMb − GMは、ここまでの6点で、λ0.002がcounter −0.019・kitchen −0.034・bonsai +0.076 dB、λ0.008が+0.004・−0.036・−0.080 dB（記述）。
  - 7本目（counter λ0.0006・seed 0、7.8 GB）は、09:22:44に始まった（[mn3v3hzr](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mn3v3hzr)）。
- 2026-12-10 10:36、part bの7本目（GMb・counter λ0.0006・seed 0）が10:33:01に終わった。
  - 結果：29.843 dB、5,576,353 B、anchor 198,579、学習68.4分（[mn3v3hzr](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mn3v3hzr)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。急な落ちはない。最後の5,000回で+0.069 dB伸びた。
  - 同じ点のGM（seed 0）との差は、−0.013 dB・サイズ+0.28%。
    - 特徴のstreamが+28.9 KB、latentが−9.3 KB。終わりの特徴の量子化のスケールは4.736で、GM（4.668）より少し大きい。
    - 同じ点のO3・GD・GDbは、29.834〜29.864 dB・5.575〜5.584 MBにある。
  - 8本目（kitchen λ0.0006・seed 0、9.0 GB）は、10:35:42に始まった（[trvzoybv](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/trvzoybv)）。
- 2026-12-10 12:05、part bの8本目（GMb・kitchen λ0.0006・seed 0）が12:02:34に終わった。
  - 結果：31.769 dB、5,968,103 B、anchor 232,334、学習84.8分（[trvzoybv](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/trvzoybv)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。急な落ちはない。最後の5,000回で+0.188 dB伸びた。
  - 同じ点のGM（seed 0）との差は、+0.004 dB・サイズ+0.09%。テストのPSNRは、5,000回から30,000回まで、GMと0.02 dB以内で並んだ。
  - この点は、GDb（seed 0）が最後の500回で崩れた点である（31.325 dB）。GMbは崩れなかった。同じ点のO3・GD・GMは31.761〜31.788 dB。
  - 9本目（bonsai λ0.0006・seed 0、9.6 GB）は、12:05:08に始まった（[dlnm2z0h](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/dlnm2z0h)）。seed 0の9本の最後である。
- 2026-12-10 14:00、part bの9本目（GMb・bonsai λ0.0006・seed 0）が13:55:49に終わった。
  - 結果：33.050 dB、4,889,265 B、anchor 238,585、学習108.9分（[dlnm2z0h](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/dlnm2z0h)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。急な落ちはない。
  - 同じ点のGM（seed 0）との差は、+0.109 dB・サイズ+0.78%。
    - 25,000回のテストでは、GMと同じだった（32.817 vs 32.818 dB）。最後の5,000回の伸びが、GMより大きかった（+0.233 vs +0.123 dB）。
    - GMは、最後の剪定の後に、Gaussのスケールの量子化のスケールが下がった（最大15.446から終わりに13.269、logで−0.152。4つのstreamの和は−0.215）。GMbは−0.048（和は−0.062）。
    - streamの差（GMb − GM）：latent +14.1 KB、Gaussのスケール +12.3 KB、offset +6.2 KB、特徴 +5.8 KB。
    - 同じ点のO3・GD・GDbは、33.015・32.994・32.936 dB。
  - これでGMbのseed 0の9本がそろった。seed 0のGMb − GM（サイズを合わせない生のPSNRの差、記述）：
    - λ0.0006：counter −0.013、kitchen +0.004、bonsai +0.109 dB
    - λ0.002：−0.019、−0.034、+0.076 dB
    - λ0.008：+0.004、−0.036、−0.080 dB
    - 9点の平均は+0.001 dB。自動の表では、seed 0の平均曲線のBD-rate（GMb vs GM）が、PSNR / SSIM / LPIPSで+0.02% / +0.31% / +0.05%。
    - H51-D・H51-DN・H51-Pは、決まりのとおり、seed 1の9本がそろってから判定する。
  - 10本目（counter λ0.002・seed 1、7.8 GB）は、13:58:26に始まった（[139mqf3u](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/139mqf3u)）。
- 2026-12-10 15:05、part bの10本目（GMb・counter λ0.002・seed 1）が15:00:46に終わった。seed 1の1本目である。
  - 結果：29.508 dB、3,080,032 B、anchor 140,613、学習60.5分（[139mqf3u](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/139mqf3u)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。
  - 15,000回の記録で、Gaussのスケールの量子化のスケールが一度落ちて（9.801 → 8.257、logで−0.171）、次の記録から戻った（16,000回で9.342）。テストのPSNRに乱れはない。最後の5,000回で+0.084 dB伸びた。
  - 同じ点のGM（seed 1）との差は、+0.025 dB・サイズ−0.20%（特徴のstreamが−10.0 KB、latentが−5.1 KB、offsetが+5.1 KB）。
    - テストのPSNRは、5,000回から25,000回まで、GMと0.03 dB以内で並んだ。
    - 同じ点のO3・GD・GDb（seed 1）は、29.484・29.508・29.524 dB、3.075〜3.081 MB。
  - 11本目（kitchen λ0.002・seed 1、9.0 GB）は、15:03:20に始まった（[ofhq77px](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ofhq77px)）。
- 2026-12-10 16:30、part bの11本目（GMb・kitchen λ0.002・seed 1）が16:22:43に終わった。
  - 結果：30.908 dB、3,012,263 B、anchor 169,609、学習77.4分（[ofhq77px](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ofhq77px)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。量子化のスケールの急な落ちはない。
  - 同じ点のGM（seed 1）との差は、−0.157 dB・サイズ+2.21%。画質もサイズも悪い。
    - 同じ点のO3・GD・GDb（seed 1）は、31.029・31.049・31.057 dB、2.942〜2.955 MB。GMbだけが離れている。
    - streamの差（GMb − GM）：特徴 +56.7 KB、Gaussのスケール +9.9 KB、latent −3.2 KB。
  - 差は、最後の剪定（25,000回）の後に開いた（記述）。
    - テストのPSNR：25,000回はGMと−0.025 dB（30.963 vs 30.988）。その後、GMbは30.908へ下がり（−0.055 dB）、GMは31.065へ伸びた（+0.077 dB）。
    - 剪定で残した数は、GMとほぼ同じ（anchor 169,609 vs 169,316、offset 293,683 vs 293,349）。
    - 学習の記録（同じseedなので、同じ回は同じ視点）：25,500回まではGMと並ぶ。26,000回からは、どの記録でもGMbの学習のPSNRが0.09〜0.42 dB低い。
    - 28,000回からは、GMbの特徴の量子化のスケールがGMより高い（GMbは2.48〜2.52、GMは2.39〜2.45。終わりは2.521 vs 2.403）。予測のサイズも、GMbは2.99〜3.01 MBで、GMの2.94〜2.97 MBより大きい。量子化が細かくbyteが多いのに、画質は低い。
    - 15,000回のテストでも、GMbは一度GMより0.213 dB低く（30.670 vs 30.883）、20,000回で戻った。
  - 12-09のGDb（kitchen λ0.0006・seed 0）の崩れとは、形が違う。GDbは最後の500回で急に落ちた。GMbは、剪定の後の26,000回から差が開き、終わりまでそのまま続いた。
  - 12本目（bonsai λ0.002・seed 1、9.6 GB）は、16:25:13に始まった（[7pkhw258](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7pkhw258)）。
- 2026-12-10 18:10、part bの12本目（GMb・bonsai λ0.002・seed 1）が18:04:35に終わった。
  - 結果：32.376 dB、2,505,376 B、anchor 158,303、学習97.2分（[7pkhw258](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7pkhw258)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。急な落ちはない。最後の5,000回で+0.388 dB伸びた（GMは+0.367 dB）。
  - 同じ点のGM（seed 1）との差は、+0.088 dB・サイズ−0.10%。
    - 25,000回のテストで、すでに+0.067 dB上だった（31.988 vs 31.921 dB）。
    - streamの差（GMb − GM）：特徴 −9.9 KB、latent +9.9 KB、offset −4.7 KB。
    - 同じ点のO3・GD・GDb（seed 1）は、32.303・32.349・32.370 dB、2.510〜2.512 MB。
  - 13本目（counter λ0.008・seed 1、7.8 GB）は、18:07:14に始まった（[g84dmkr7](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/g84dmkr7)）。
- 2026-12-10 19:15、part bの13本目（GMb・counter λ0.008・seed 1）が19:07:03に終わった。
  - 結果：28.219 dB、1,096,501 B、anchor 68,744、学習58.1分（[g84dmkr7](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/g84dmkr7)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。
  - 最後の剪定の後（25,500回）に、anchor_latentのスケールが落ちて（logで−0.159）戻った。同じ点のGM（seed 1）にも、同じ落ちがある（−0.181）。
  - 同じ点のGM（seed 1）との差は、−0.158 dB・サイズ+0.95%。11本目と同じく、画質もサイズも悪い。
    - 25,000回のテストでは、GMと同じだった（28.242 vs 28.236 dB）。最後の5,000回で、GMbは−0.023 dB、GMは+0.140 dB動いた。
    - 26,500回から、GMbの特徴の量子化のスケールがGMより高い（終わりは1.514 vs 1.331）。特徴のstreamは+10.1 KB。Gaussのスケールの量子化のスケールは、終わりに8.29から7.717へ下がった（logで−0.072）。
    - 同じ視点での学習のPSNRの差は、25,500回から−0.14〜+0.06 dBで、11本目ほどはっきりしない。
    - 同じ点のO3・GD・GDb（seed 1）は、28.362・28.354・28.185 dB。GDbもこの点で低い（12-09に記録した、17,500〜18,000回の乱れ）。
  - ここまでの13点のGMb − GM（記述）：
    - 25,000回のテストの差は、−0.025〜+0.067 dB（13点のうち11点で±0.025 dB以内）。
    - 終わりの差は、−0.158〜+0.109 dB。差の大部分は、最後の剪定の後の5,000回で開いた。
    - 差の大きい負の2点（seed 1のkitchen λ0.002・counter λ0.008）は、どちらも、GMbの終わりの特徴の量子化のスケールがGMより高く（logで+0.048・+0.129）、最後の5,000回のPSNRが下がった点である。ただし、スケールが高くても伸びた点もある（seed 0のbonsai λ0.0006：+0.024で+0.109 dB）。
  - 14本目（kitchen λ0.008・seed 1、9.0 GB）は、19:09:23に始まった（[jzkphlcf](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/jzkphlcf)）。
- 2026-12-10 20:35、part bの14本目（GMb・kitchen λ0.008・seed 1）が20:29:31に終わった。
  - 結果：29.412 dB、959,239 B、anchor 75,862、学習78.2分（[jzkphlcf](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/jzkphlcf)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。急な落ちはない。最後の5,000回で+0.171 dB伸びた（GMは+0.188 dB）。
  - 同じ点のGM（seed 1）との差は、−0.025 dB・サイズ−0.38%（特徴のstreamが−7.2 KB、latentが+3.8 KB）。
    - 25,000回のテストでは、−0.008 dB（29.241 vs 29.249 dB）。
    - 15,000回のテストでは、GMが一度下がっていた（29.294 dB、GMbは29.638 dB）。20,000回で並んだ。
    - 同じ点のO3・GD・GDb（seed 1）は、29.420・29.462・29.433 dB、0.958〜0.965 MB。
  - 15本目（bonsai λ0.008・seed 1、9.6 GB）は、20:32:01に始まった（[mqihtzgt](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mqihtzgt)）。
- 2026-12-10 22:15、part bの15本目（GMb・bonsai λ0.008・seed 1）が22:10:42に終わった。
  - 結果：30.542 dB、959,582 B、anchor 75,881、学習96.8分（[mqihtzgt](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mqihtzgt)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。急な落ちはない。
  - 同じ点のGM（seed 1）との差は、+0.035 dB・サイズ−0.29%。streamの差は、どれも1.5 KB以内。
    - 25,000回のテストでは、GMbが−0.101 dB低かった（30.123 vs 30.224 dB）。最後の5,000回の伸びが、GMより大きかった（+0.419 vs +0.283 dB）。
    - 25,000回の差（−0.101 dB）は、ここまでの15点で最も大きい。13本目のときに書いた「25,000回の差は−0.025〜+0.067 dB」は、15点では−0.101〜+0.067 dBになる。
    - 同じ点のO3・GD・GDb（seed 1）は、30.539・30.538・30.496 dB、0.958〜0.964 MB。
  - 16本目（counter λ0.0006・seed 1、7.8 GB）は、22:13:39に始まった（[60reodhc](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/60reodhc)）。
- 2026-12-10 23:20、part bの16本目（GMb・counter λ0.0006・seed 1）が23:14:55に終わった。
  - 結果：29.838 dB、5,557,027 B、anchor 198,542、学習59.2分（[60reodhc](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/60reodhc)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。急な落ちはない。
  - 同じ点のGM（seed 1）との差は、−0.092 dB・サイズ−0.02%。
    - 25,000回のテストでは、GMと同じだった（29.784 vs 29.786 dB）。最後の5,000回の伸びが、GMより小さかった（+0.054 vs +0.144 dB）。
    - streamの差（GMb − GM）：latent −25.5 KB、Gaussのスケール +12.5 KB、offset +7.2 KB、特徴 +3.8 KB。
    - 同じ点のO3・GD・GDb（seed 1）は、29.859・29.856・29.931 dB、5.559〜5.577 MB。この点では、GMとGDbが高く（29.930・29.931 dB）、O3・GD・GMbが低い（29.838〜29.859 dB）。
  - 17本目（kitchen λ0.0006・seed 1、9.0 GB）は、23:17:38に始まった（[g8hkl4k5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/g8hkl4k5)）。
- 2026-12-11 00:32、part bの17本目（GMb・kitchen λ0.0006・seed 1）が00:29:24に終わった。
  - 結果：31.610 dB、5,985,562 B、anchor 232,561、学習71.8分（[g8hkl4k5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/g8hkl4k5)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。急な落ちはない。
  - 同じ点のGM（seed 1）との差は、−0.034 dB・サイズ−0.02%。
    - 25,000回のテストでは、ほぼ同じだった（31.605 vs 31.609 dB）。最後の5,000回の伸びが、GMより小さかった（+0.005 vs +0.035 dB）。
    - streamの差（GMb − GM）：Gaussのスケール −8.1 KB、offset +2.8 KB、latent +2.0 KB、特徴 +0.8 KB。終わりのGaussのスケールの量子化のスケールは、GMbが低い（15.811 vs 16.723）。
    - 同じ点のO3・GD・GDb（seed 1）は、31.647・31.624・31.625 dB、5.988〜5.997 MB。
  - ここまでの17点のGMb − GM（記述）：25,000回の差は−0.100〜+0.067 dB（13点が±0.025 dB以内）、終わりの差は−0.158〜+0.109 dB。15本目に書いた−0.101 dBは、丸めた値どうしの差である（丸める前は−0.100 dB）。
  - 18本目（bonsai λ0.0006・seed 1、9.6 GB）は、00:31:56に始まった（[l5hmejmu](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/l5hmejmu)）。これがGMbの最後のrunで、終わったらH51-D・H51-DN・H51-Pを判定する。
- 2026-12-11 20:19、part bの18本目（GMb・bonsai λ0.0006・seed 1）は01:52:37に終わり、part bのキューは01:54:38に終わっていた（このあと02:37ごろにマシンが止まり、20:11ごろに再起動した。このノートのrunは、止まる前にすべて終わっていた）。
  - 結果：33.050 dB、4,862,068 B、anchor 238,270、学習80.7分（[l5hmejmu](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/l5hmejmu)）。
  - 台帳の成分の合計は`scene.bin`と一致し、`decode_check`も通った（maskも一致）。急な落ちはない。
  - 同じ点のGM（seed 1）との差は、+0.049 dB・サイズ−0.96%（特徴のstreamが−50.0 KB、latentが+7.4 KB、offsetが−6.0 KB）。
    - 25,000回のテストでは+0.031 dB（32.687 vs 32.656 dB）。最後の5,000回の伸びは、+0.363 vs +0.345 dB。
    - 同じ点のO3・GD・GDb（seed 1）は、33.034・33.030・33.013 dB、4.870〜4.896 MB。
  - 18点のGMb − GM（記述）：25,000回の差は−0.100〜+0.067 dB、終わりの差は−0.158〜+0.109 dB（17点のときと同じ）。
  - GMbの18本がそろったので、H51-D・H51-DN・H51-Pを判定した（下の「結論」）。

## 結論

### H51・H51-N（GDbの18本で判定。2026-12-09 23:00。H51-D・H51-DN・H51-Pは、GMbの18本がそろってから）

- **H51（H47の再現）：成立。**
  - GDb vs O3の2 seedの平均曲線で、PSNRのBD-rateは−5.49%（基準は−1%以下）。
  - SSIMは−3.62%、LPIPSは−3.28%で、どちらも0以下。
- **H51-N（seedの揺れを踏まえた強さ）：不成立。**
  - 18点の対応のある比べで、+0.017 ± 0.046 dB（t = +0.38、正の点は11/18）。
  - 平均は2 SE（0.091 dB）に届かない。drop-oneの最小は−0.016 dBで、0を下回る。
- 事前に決めた分岐：「BD-rateの規則では再現したが、2 seedの揺れからは分けきれない」と記録する。
  - 最終の評価で点を増やして分けることにする。その事前登録には、seedの揺れを踏まえた基準を入れる。
  - 最終の評価の事前登録は、H51-Pの判定が出てから書く。H51-Pの分岐が、最終の評価で、系ごとに学ぶ段を2つのseedで回すかを決めるためである。
- 読み方（記述。判定は変えない）：
  - BD-rateの−5.49%と、対応のある比べの+0.017 dB・BD-PSNRの+0.044 dBが食い違う。主な理由は、端の点の扱いである。
    - seed 0のBD-rate（−7.79%）には、GDbのkitchen λ0.0006・seed 0の崩れを、得として数える効き方が入る（経過の06:23の読み方、[E037](E037_feature_slices.md)の「方法の注意」）。seed 1のBD-rateは−2.35%。
    - 対応のある比べで|d|の大きい3点は、どれも崩れか乱れの点である。
      - O3のcounter λ0.008・seed 0の崩れ：+0.575 dB（E047のH47でも+0.555 dB）。
      - GDbのkitchen λ0.0006・seed 0の崩れ：−0.455 dB。
      - GDbのcounter λ0.008・seed 1の、学習の途中の乱れ：−0.203 dB。
    - O3の崩れの1点を抜くと、平均は−0.016 ± 0.034 dBになる。どの1点を抜いても、平均は2 SEを超えない。
  - 同じ系の、符号化のseedだけの差（揺れの目安）：
    - GDbではBD-rate +5.28%（BD-PSNR −0.028 dB）、O3では−0.24%（+0.032 dB）。
    - H51のBD-rateの大きさは、この揺れと同じ桁にある。
  - E047のH47（GD vs O3）も、同じ対応のある比べでは+0.052 ± 0.032 dB（t = +1.64）で、H51-Nの基準には届いていなかった。
  - H51-PのGDの側（GDb vs GD）は−0.035 ± 0.027 dB（t = −1.31）で、|平均| > 2 SEに届かない。
    - |d|の大きい2点は、GDbの崩れ（−0.429 dB）と途中の乱れ（−0.186 dB）である。
    - H51-Pの判定は、GMbの側（GMb vs GM）がそろってから、まとめて行う。

### H51-D・H51-DN・H51-P（GMbの18本がそろった。2026-12-11 20:19）

- 事前の基準で判定した（外れ値は除かない。数字は下の自動の表）。

  | 仮説 | 比べ | 基準 | 値 | 判定 |
  |---|---|---|---|---|
  | H51-D（H47-Dの再現） | GDb vs GMb | 2 seedの平均曲線で、PSNRのBD-rate ≤ −0.5%、SSIM・LPIPS ≤ 0 | −5.61% / −2.53% / −2.08%（BD-PSNR +0.035 dB） | **成立** |
  | H51-DN | GDb vs GMb | 18点の対応のある比べで、平均 > 2 SE、drop-oneの最小 > 0 | −0.009 ± 0.029 dB（t = −0.30、正 11/18、drop-oneの最小 −0.020） | **不成立** |
  | H51-P（GD） | GDb vs GD | 対応のある比べで、\|平均\| > 2 SE | −0.035 ± 0.027 dB（t = −1.31） | **差が見えない** |
  | H51-P（GM） | GMb vs GM | 同上 | −0.016 ± 0.019 dB（t = −0.86） | **差が見えない** |

- 事前に決めた分岐：
  - **H51-P：どちらの組でも差が見えない。** 「学ぶ段どうしの差は、2 seedの符号化の揺れの中にある」と記録する。その大きさは次のとおり。
    - GDb vs GD：−0.035 ± 0.027 dB（BD-PSNR −0.006 dB）。GMb vs GM：−0.016 ± 0.019 dB（BD-PSNR −0.015 dB）。2つの形をまとめた36点（GDb・GMb vs GD・GM）：−0.025 ± 0.016 dB。
    - 符号化のseedだけの差（同じ系のseed 1 vs seed 0、9点）は、−0.042 dB（GMb）〜+0.066 dB（O3）。
    - 系ごとに学ぶ段1回の比べを、これまでどおり使う。H47-D・H49-D・H46-S・H46-Dに、学ぶ段どうしの差の記述を足す分岐（差が見えたとき）には当たらない。
  - **H51-Dは成立し、H51-DNは不成立。** 事前の分岐は、「両方が成立」と「H51-Dが不成立」の2つしか書いていなかった。この組み合わせは書いていなかった。
    - そこで、どちらの記録もしない。つまり、「潰れた辞書の枝に、学ぶ段のseedによらない効き目がある」とも、「H47-Dの差は学ぶ段どうしの差だった」とも書かない。
    - 事実として、次のように記録する：辞書あり・なしの差は、別の学ぶ段でも、BD-rateの規則では再現した。点ごとの比べでは揺れの中にある。H51・H51-Nと同じ食い違い方である。
    - E049のGDN vs GMを「その上で読む」条件（両方の成立）は、満たさない。
  - H51・H51-N（12-09）の分岐は変わらない。「BD-rateの規則では再現したが、2 seedの揺れからは分けきれない」。最終の評価で点を増やして分け、その事前登録にseedの揺れを踏まえた基準を入れる。H51-Pで差が見えなかったので、最終の評価では、系ごとに学ぶ段を1回だけ回す（GD6を使う）。
- 読み方（記述。判定は変えない）：
  - H51-DのBD-rate（−5.61%）と、対応のある比べ（−0.009 dB）が食い違う。
    - 18点の同じサイズでの差の両端は、崩れ・乱れの点である。
      - 負の端は、GDbのkitchen λ0.0006・seed 0の崩れ（−0.438 dB）。
      - 正の端は、GMbのkitchen λ0.002・seed 1（+0.173 dB）。GMbは、最後の5,000回にPSNRが下がり、ファイルが大きくなった点である（経過の11本目）。
      - 次に大きいのは、bonsai λ0.0006・seed 0の−0.128 dB。
      - |d| > 0.1 dBのこの3点を除いた15点では、+0.016 ± 0.010 dB（drop-oneの最小 +0.010）。2 SE（0.021 dB）には届かない。除くのは記述のためで、判定は除かない18点で行った。
    - BD-rateは、シーンで大きく違う（seed 0 / seed 1）。
      - kitchen：−12.16%（BD-PSNR +0.015 dB）/ −11.85%（+0.127 dB）。
      - counter：−3.55% / +1.64%。
      - bonsai：−5.45% / +0.60%。
      - kitchenの曲線は平らなので（λ0.002から0.0006で、ファイルが約2倍、PSNRは+0.6 dB）、小さなPSNRの差が大きなBD-rateになる。
    - 2つの学ぶ段をまとめた形の比べ（GD・GDb vs GM・GMb、36点）は、+0.001 ± 0.015 dB。BD-rateは−4.06% / −1.81% / −1.20%、BD-PSNRは+0.030 dB。
  - まとめ（記述）：
    - 潰れた辞書の枝（anchorによらない1つのベクトル）を足すと、BD-rateは、2つの学ぶ段のどちらでも同じ向き（負）に出た。
    - ただし、同じサイズでの点ごとの差は、0と分けられない。
    - BD-rateの大きさは、平らなRD曲線と、崩れ・乱れの数点に多く依っている。
    - Aの段の後では、GD vs GMは−0.004 ± 0.005 dBだった（[E053](E053_anneal_all_arms.md)。見える差なし）。GDb vs GMbも、E053のpart c（12-11に足した）で、Aの後に読む。
- 次：分岐どおり、最終の評価（取っておいた10シーン）を事前登録する。判定には、seedの揺れを踏まえた基準（同じサイズでの対応のある比べ）を入れる。
- 追記（2026-12-12 09:30。記述で、判定は変えない）：[E053](E053_anneal_all_arms.md)の部分cで、GDb・GMbの18本ずつにAの段を当てた（09:24にそろった）。
  - GDb vs GMb（H51-DNと同じ比べ）：Aの後は−0.016 ± 0.016 dB（8/18が正）で、見える差ではない。BD-rateは−2.40% / −1.43% / −0.98%（BD-PSNR +0.012 dB）で、やはり対応のある比べと逆を向く。理由（3点のPCHIPと崩れた点）は、E053の結論に書いた。
  - H51-Pの組（Aの後）：GDb vs GDは−0.029 ± 0.015 dB（t = −1.99）、GMb vs GMは−0.017 ± 0.008 dB（t = −2.20）、まとめた36点は−0.023 ± 0.008 dB。
    - H51-Pの規則（|平均| > 2 SE）は、Aの後では、GMの側とまとめた36点で届き、GDの側はわずかに届かない。
    - 30,000回での判定（どちらの組も差が見えない）と、その分岐（最終の評価は学ぶ段1回、GD6）は変えない。最終の評価（[E071](E071_final_eval_geo.md)）の結論は、GD6という1つの学ぶ段についてのものとして書く（E071に、結果の前に記録した）。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.pretrain_seed` が自動生成。開発用の3シーン × 3レート × 2 seed）

判定と比べ（runの数：O3 seed 0：9/9、O3 seed 1：9/9、GD seed 0：9/9、GD seed 1：9/9、GDb seed 0：9/9、GDb seed 1：9/9、GM seed 0：9/9、GM seed 1：9/9、GMb seed 0：9/9、GMb seed 1：9/9）：

| 比較 | 基準 | BD-rate seed 0：PSNR / SSIM / LPIPS | seed 1 | 2 seedの平均曲線 | BD-PSNR（2 seed） | 対応のある比べ（18点） | 判定 |
|---|---|---|---|---|---|---|---|
| H51：GDb vs O3 | PSNR BD ≤ -1%、SSIM・LPIPS ≤ 0 | -7.79% / -5.52% / -5.54% | -2.35% / -1.51% / -1.23% | -5.49% / -3.62% / -3.28% | +0.044 dB | +0.017 ± 0.046 dB（t = +0.38、正 11/18、drop-oneの最小 -0.016） | **成立** |
| H51-N：GDb vs O3 | 対応のある比べ：平均 > 2 SE、drop-oneの最小 > 0 | -7.79% / -5.52% / -5.54% | -2.35% / -1.51% / -1.23% | -5.49% / -3.62% / -3.28% | +0.044 dB | +0.017 ± 0.046 dB（t = +0.38、正 11/18、drop-oneの最小 -0.016） | **不成立** |
| H51-D：GDb vs GMb | PSNR BD ≤ -0.5%、SSIM・LPIPS ≤ 0 | -6.72% / -1.97% / -2.18% | -4.04% / -2.76% / -2.30% | -5.61% / -2.53% / -2.08% | +0.035 dB | -0.009 ± 0.029 dB（t = -0.30、正 11/18、drop-oneの最小 -0.020） | **成立** |
| H51-DN：GDb vs GMb | 対応のある比べ：平均 > 2 SE、drop-oneの最小 > 0 | -6.72% / -1.97% / -2.18% | -4.04% / -2.76% / -2.30% | -5.61% / -2.53% / -2.08% | +0.035 dB | -0.009 ± 0.029 dB（t = -0.30、正 11/18、drop-oneの最小 -0.020） | **不成立** |
| H51-P（GD）：GDb vs GD | 対応のある比べ：平均の絶対値 > 2 SE | -2.95% / -0.44% / -1.44% | +0.10% / +0.15% / +0.67% | -1.72% / -0.31% / -0.22% | -0.006 dB | -0.035 ± 0.027 dB（t = -1.31、正 10/18、drop-oneの最小 -0.041） | **差が見えない** |
| H51-P（GM）：GMb vs GM | 対応のある比べ：平均の絶対値 > 2 SE | +0.02% / +0.31% / +0.05% | +2.17% / +2.95% / +2.96% | +1.08% / +1.61% / +1.49% | -0.015 dB | -0.016 ± 0.019 dB（t = -0.86、正 8/18、drop-oneの最小 -0.023） | **差が見えない** |
| 記述（seed 1の共有の符号器 vs O3）：GMb vs O3 |  | -1.13% / -3.47% / -3.38% | +1.86% / +1.34% / +1.13% | +0.14% / -1.09% / -1.21% | +0.009 dB | +0.026 ± 0.037 dB（t = +0.71、正 9/18、drop-oneの最小 -0.007） |  |
| 記述（E047のH47）：GD vs O3 |  | -4.58% / -4.85% / -4.03% | -2.49% / -1.71% / -1.91% | -3.73% / -3.28% / -3.03% | +0.050 dB | +0.052 ± 0.032 dB（t = +1.64、正 10/18、drop-oneの最小 +0.022） |  |
| 記述（E047のH47-D）：GD vs GM |  | -3.58% / -1.13% / -0.64% | -2.18% / -0.15% / -0.14% | -2.86% / -0.64% / -0.38% | +0.026 dB | +0.010 ± 0.011 dB（t = +0.93、正 10/18、drop-oneの最小 +0.003） |  |
| 記述（E047のGM vs O3）：GM vs O3 |  | -1.07% / -3.80% / -3.42% | -0.31% / -1.56% / -1.78% | -0.89% / -2.67% / -2.66% | +0.024 dB | +0.042 ± 0.036 dB（t = +1.18、正 9/18、drop-oneの最小 +0.010） |  |

揺れの目安（記述）：同じ系の、符号化のseed 1 vs seed 0（9点の対応のある比べ）：

| 系 | BD-rate PSNR / SSIM / LPIPS | BD-PSNR | 対応のある比べ（9点） |
|---|---|---|---|
| O3 | -0.24% / -2.17% / -1.35% | +0.032 dB | +0.066 ± 0.076 dB（t = +0.88、正 6/9、drop-oneの最小 -0.003） |
| GD | +2.07% / +1.11% / +0.87% | -0.024 dB | -0.024 ± 0.022 dB（t = -1.10、正 5/9、drop-oneの最小 -0.032） |
| GM | +0.63% / +0.12% / +0.37% | -0.009 dB | -0.012 ± 0.024 dB（t = -0.51、正 5/9、drop-oneの最小 -0.023） |
| GDb | +5.28% / +1.82% / +3.08% | -0.028 dB | +0.016 ± 0.045 dB（t = +0.35、正 4/9、drop-oneの最小 -0.020） |
| GMb | +2.73% / +2.72% / +3.27% | -0.037 dB | -0.042 ± 0.036 dB（t = -1.16、正 4/9、drop-oneの最小 -0.055） |

2つの学ぶ段でまとめた比べ（記述。平均曲線は系ごとの2 seedの平均曲線の平均。対応のある比べは、2組の18点を合わせた36点）：

| 比較 | BD-rate PSNR / SSIM / LPIPS | BD-PSNR | 対応のある比べ（36点） |
|---|---|---|---|
| 形：GD・GDb vs GM・GMb | -4.06% / -1.81% / -1.20% | +0.030 dB | +0.001 ± 0.015 dB（t = +0.04、正 21/36、drop-oneの最小 -0.004） |
| 学ぶ段のseed：GDb・GMb vs GD・GM | -0.00% / +0.44% / +0.68% | -0.011 dB | -0.025 ± 0.016 dB（t = -1.58、正 18/36、drop-oneの最小 -0.029） |

シーンごと（2 seedの平均曲線、記述。PSNRのBD-rate / BD-PSNR）：

| 比較 | counter | kitchen | bonsai |
|---|---|---|---|
| GDb vs O3 | -7.27% / +0.088 dB | -4.98% / +0.007 dB | -3.82% / +0.035 dB |
| GDb vs GMb | -1.34% / +0.016 dB | -11.33% / +0.072 dB | -2.52% / +0.012 dB |
| GDb vs GD | +0.58% / -0.008 dB | -3.37% / -0.010 dB | -1.15% / -0.002 dB |
| GMb vs GM | +0.06% / -0.018 dB | +8.41% / -0.085 dB | -4.40% / +0.062 dB |
| GMb vs O3 | -6.04% / +0.072 dB | +6.88% / -0.066 dB | -1.37% / +0.023 dB |
| GD vs O3 | -7.95% / +0.096 dB | -1.27% / +0.016 dB | -2.71% / +0.037 dB |
| GD vs GM | -1.93% / +0.006 dB | +0.03% / -0.003 dB | -5.82% / +0.076 dB |
| GM vs O3 | -6.07% / +0.091 dB | -1.28% / +0.019 dB | +3.19% / -0.039 dB |

共有の部品を学ぶ段（DL3DVの6シーン。各シーンは、共有の部品を送らずに符号化した。記述）：

| 学習 | 学ぶ段のseed | シーン | λ | PSNR / SSIM / LPIPS | MB | 辞書：実質の項目 / 最上位の割合 / 項のRMS比 |
|---|---|---|---|---|---|---|
| GD6 | 0 | 074b6597 | 0.0006 | 37.627 / 0.9780 / 0.0802 | 2.035 | 1.0 / 1.00 / 1.02 |
| GD6 | 0 | 43975fac | 0.002 | 31.943 / 0.8892 / 0.1817 | 1.487 | 1.0 / 1.00 / 0.88 |
| GD6 | 0 | 6fbb0354 | 0.008 | 30.834 / 0.8891 / 0.1788 | 1.026 | 1.0 / 1.00 / 1.04 |
| GD6 | 0 | 9689fea8 | 0.0006 | 31.554 / 0.9492 / 0.1645 | 2.115 | 1.0 / 1.00 / 0.98 |
| GD6 | 0 | a9b62a77 | 0.002 | 30.632 / 0.9386 / 0.1121 | 3.049 | 1.0 / 1.00 / 1.01 |
| GD6 | 0 | bc292846 | 0.008 | 31.395 / 0.9297 / 0.1867 | 0.755 | 1.0 / 1.00 / 0.97 |
| GD6b | 1 | 074b6597 | 0.0006 | 37.479 / 0.9778 / 0.0804 | 2.044 | 1.0 / 1.00 / 1.19 |
| GD6b | 1 | 43975fac | 0.002 | 32.041 / 0.8899 / 0.1807 | 1.488 | 1.0 / 1.00 / 1.15 |
| GD6b | 1 | 6fbb0354 | 0.008 | 30.856 / 0.8890 / 0.1790 | 1.028 | 1.0 / 1.00 / 1.20 |
| GD6b | 1 | 9689fea8 | 0.0006 | 31.537 / 0.9490 / 0.1645 | 2.117 | 1.0 / 1.00 / 1.11 |
| GD6b | 1 | a9b62a77 | 0.002 | 30.778 / 0.9391 / 0.1116 | 3.066 | 1.0 / 1.00 / 1.14 |
| GD6b | 1 | bc292846 | 0.008 | 31.507 / 0.9298 / 0.1873 | 0.756 | 1.0 / 1.00 / 1.06 |
| GM6 | 0 | 074b6597 | 0.0006 | 37.693 / 0.9780 / 0.0802 | 2.040 | — |
| GM6 | 0 | 43975fac | 0.002 | 31.926 / 0.8888 / 0.1823 | 1.483 | — |
| GM6 | 0 | 6fbb0354 | 0.008 | 30.811 / 0.8892 / 0.1790 | 1.026 | — |
| GM6 | 0 | 9689fea8 | 0.0006 | 31.426 / 0.9490 / 0.1646 | 2.130 | — |
| GM6 | 0 | a9b62a77 | 0.002 | 30.618 / 0.9386 / 0.1122 | 3.047 | — |
| GM6 | 0 | bc292846 | 0.008 | 31.458 / 0.9293 / 0.1874 | 0.751 | — |
| GM6b | 1 | 074b6597 | 0.0006 | 37.428 / 0.9778 / 0.0803 | 2.028 | — |
| GM6b | 1 | 43975fac | 0.002 | 32.067 / 0.8897 / 0.1812 | 1.486 | — |
| GM6b | 1 | 6fbb0354 | 0.008 | 30.852 / 0.8891 / 0.1791 | 1.031 | — |
| GM6b | 1 | 9689fea8 | 0.0006 | 31.554 / 0.9490 / 0.1646 | 2.119 | — |
| GM6b | 1 | a9b62a77 | 0.002 | 30.750 / 0.9390 / 0.1119 | 3.146 | — |
| GM6b | 1 | bc292846 | 0.008 | 31.452 / 0.9298 / 0.1877 | 0.758 | — |

| 学習 | 時間・最大のGPUメモリ | seed 0のブロックからの距離（相対L2） |
|---|---|---|
| GD6 | 9.47時間、最大5.20 GiB | （seed 0） |
| GD6b | 10.04時間、最大5.19 GiB | 1.363（12個のテンソル） |
| GM6 | 11.10時間、最大4.33 GiB | （seed 0） |
| GM6b | 14.82時間、最大4.33 GiB | 1.453（4個のテンソル） |

同じ点の比べ（符号化のseed 0。PSNR / MB）：

| シーン | λ | O3 | GD | GDb | GM | GMb | ΔPSNR GDb − GD / サイズ比 − 1 | ΔPSNR GMb − GM / サイズ比 − 1 | streamの差 GDb − GD（特徴 / offset / Gaussのスケール / 位置のスケール / latent / 確率モデル、KB） | W&B（GDb · GMb） |
|---|---|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 29.834 / 5.580 | 29.859 / 5.584 | 29.864 / 5.575 | 29.857 / 5.561 | 29.843 / 5.576 | +0.005 / -0.16% | -0.013 / +0.28% | -21.3 / +2.0 / -1.4 / +0.6 / +11.6 / +0.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/h16cl7td) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mn3v3hzr) |
| counter | 0.002 | 29.412 / 3.110 | 29.471 / 3.086 | 29.485 / 3.088 | 29.463 / 3.089 | 29.444 / 3.082 | +0.014 / +0.05% | -0.019 / -0.22% | +19.2 / +4.1 / +0.7 / +1.1 / -23.0 / +0.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ug53g741) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/w9wkmwou) |
| counter | 0.008 | 27.766 / 1.092 | 28.319 / 1.090 | 28.335 / 1.087 | 28.344 / 1.085 | 28.348 / 1.088 | +0.016 / -0.24% | +0.004 / +0.29% | -2.6 / +1.1 / -1.5 / +0.1 / +0.2 / +0.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/51m3zjhs) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/nk8zfuda) |
| kitchen | 0.0006 | 31.788 / 5.985 | 31.761 / 5.974 | 31.325 / 5.929 | 31.765 / 5.963 | 31.769 / 5.968 | -0.436 / -0.76% | +0.004 / +0.09% | -12.9 / -16.8 / +8.3 / -0.4 / -23.4 / +0.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4h1clslk) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/trvzoybv) |
| kitchen | 0.002 | 31.180 / 2.955 | 31.159 / 2.952 | 31.156 / 2.954 | 31.151 / 2.967 | 31.117 / 2.957 | -0.002 / +0.05% | -0.034 / -0.35% | +30.6 / +0.1 / +4.9 / +1.3 / -34.4 / +0.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wuj8d3p4) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ruq4i7jh) |
| kitchen | 0.008 | 29.370 / 0.978 | 29.455 / 0.963 | 29.495 / 0.966 | 29.497 / 0.964 | 29.461 / 0.972 | +0.040 / +0.38% | -0.036 / +0.89% | +6.7 / +0.4 / -0.6 / -1.5 / -1.3 / +0.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/bm5ttb3n) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lq2v56or) |
| bonsai | 0.0006 | 33.015 / 4.875 | 32.994 / 4.864 | 32.936 / 4.954 | 32.941 / 4.852 | 33.050 / 4.889 | -0.058 / +1.84% | +0.109 / +0.78% | +124.3 / -4.7 / -21.7 / -0.8 / -8.0 / +0.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fwnyp6j6) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/dlnm2z0h) |
| bonsai | 0.002 | 32.349 / 2.509 | 32.373 / 2.510 | 32.381 / 2.505 | 32.240 / 2.515 | 32.316 / 2.507 | +0.008 / -0.19% | +0.076 / -0.33% | -1.8 / -1.1 / -2.5 / +0.4 / +0.7 / +0.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hod4f9v5) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mqv2jdmv) |
| bonsai | 0.008 | 30.413 / 0.950 | 30.599 / 0.967 | 30.538 / 0.969 | 30.580 / 0.962 | 30.500 / 0.965 | -0.061 / +0.14% | -0.080 / +0.27% | -0.5 / -1.2 / +2.3 / +0.5 / -0.2 / +0.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/l12fr6z4) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/96pbsvav) |

同じ点の比べ（符号化のseed 1。PSNR / MB）：

| シーン | λ | O3 | GD | GDb | GM | GMb | ΔPSNR GDb − GD / サイズ比 − 1 | ΔPSNR GMb − GM / サイズ比 − 1 | streamの差 GDb − GD（特徴 / offset / Gaussのスケール / 位置のスケール / latent / 確率モデル、KB） | W&B（GDb · GMb） |
|---|---|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 29.859 / 5.577 | 29.856 / 5.559 | 29.931 / 5.561 | 29.930 / 5.558 | 29.838 / 5.557 | +0.075 / +0.05% | -0.092 / -0.02% | +6.7 / +3.9 / +13.8 / -0.1 / -22.1 / +0.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8vwtd5b3) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/60reodhc) |
| counter | 0.002 | 29.484 / 3.081 | 29.508 / 3.075 | 29.524 / 3.077 | 29.483 / 3.086 | 29.508 / 3.080 | +0.017 / +0.05% | +0.025 / -0.20% | +6.1 / +0.2 / -0.7 / -0.3 / -3.3 / +0.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6xhtaduq) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/139mqf3u) |
| counter | 0.008 | 28.362 / 1.076 | 28.354 / 1.086 | 28.185 / 1.102 | 28.377 / 1.086 | 28.219 / 1.097 | -0.170 / +1.52% | -0.158 / +0.95% | +52.5 / -3.2 / -4.8 / -0.3 / -23.9 / +0.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/j1ak5u77) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/g84dmkr7) |
| kitchen | 0.0006 | 31.647 / 5.993 | 31.624 / 5.997 | 31.625 / 5.988 | 31.643 / 5.987 | 31.610 / 5.986 | +0.002 / -0.16% | -0.034 / -0.02% | +22.4 / +3.8 / +1.0 / +1.6 / -37.5 / +0.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/z2n6dla8) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/g8hkl4k5) |
| kitchen | 0.002 | 31.029 / 2.955 | 31.049 / 2.942 | 31.057 / 2.951 | 31.065 / 2.947 | 30.908 / 3.012 | +0.008 / +0.34% | -0.157 / +2.21% | +16.4 / +0.2 / +2.5 / -1.2 / -8.5 / +0.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5olhe6j8) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ofhq77px) |
| kitchen | 0.008 | 29.420 / 0.958 | 29.462 / 0.965 | 29.433 / 0.963 | 29.437 / 0.963 | 29.412 / 0.959 | -0.029 / -0.26% | -0.025 / -0.38% | +1.0 / +0.3 / -0.5 / -0.9 / -2.2 / +0.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8iwk0u4u) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/jzkphlcf) |
| bonsai | 0.0006 | 33.034 / 4.873 | 33.030 / 4.896 | 33.013 / 4.870 | 33.002 / 4.909 | 33.050 / 4.862 | -0.016 / -0.53% | +0.049 / -0.96% | +5.5 / -8.6 / -0.1 / -1.6 / -20.7 / +0.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1tgfuncr) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/l5hmejmu) |
| bonsai | 0.002 | 32.303 / 2.512 | 32.349 / 2.511 | 32.370 / 2.510 | 32.288 / 2.508 | 32.376 / 2.505 | +0.022 / -0.02% | +0.088 / -0.10% | +4.8 / +2.5 / -1.2 / -2.5 / -4.4 / +0.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/fqg70hw1) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7pkhw258) |
| bonsai | 0.008 | 30.539 / 0.958 | 30.538 / 0.964 | 30.496 / 0.961 | 30.507 / 0.962 | 30.542 / 0.960 | -0.042 / -0.31% | +0.035 / -0.29% | -6.5 / +0.3 / -0.8 / -0.0 / +3.5 / +0.0 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rge2gkvm) · [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mqihtzgt) |

latentのチャネルと辞書の使われ方（記述。潰れたチャネル：1 KB未満。学ぶ段の6シーンとの重なり：その平均の注意とのBhattacharyya係数。共通の項目：6シーンのうち3シーン以上が使う項目）：

| シーン | λ | seed | 潰れたch O3 / GD / GDb / GM / GMb | GDbの辞書：実質の項目 / 最上位の割合 / 項のRMS比 | GD6bの6シーンとの重なり / 共通の項目への重み |
|---|---|---|---|---|---|
| counter | 0.0006 | 0 | 1 / 2 / 2 / 2 / 2 | 1.0 / 1.00 / 1.18 | 1.00 / 1.00 |
| counter | 0.0006 | 1 | 0 / 0 / 1 / 1 / 1 | 1.0 / 1.00 / 1.18 | 1.00 / 1.00 |
| counter | 0.002 | 0 | 2 / 1 / 2 / 2 / 2 | 1.0 / 1.00 / 1.15 | 1.00 / 1.00 |
| counter | 0.002 | 1 | 0 / 1 / 1 / 1 / 2 | 1.0 / 1.00 / 1.15 | 1.00 / 1.00 |
| counter | 0.008 | 0 | 0 / 2 / 2 / 2 / 2 | 1.0 / 1.00 / 1.16 | 1.00 / 1.00 |
| counter | 0.008 | 1 | 0 / 2 / 3 / 2 / 2 | 1.0 / 1.00 / 1.16 | 1.00 / 1.00 |
| kitchen | 0.0006 | 0 | 1 / 1 / 1 / 2 / 1 | 1.0 / 1.00 / 1.19 | 1.00 / 1.00 |
| kitchen | 0.0006 | 1 | 0 / 1 / 2 / 1 / 1 | 1.0 / 1.00 / 1.19 | 1.00 / 1.00 |
| kitchen | 0.002 | 0 | 2 / 1 / 2 / 2 / 2 | 1.0 / 1.00 / 1.18 | 1.00 / 1.00 |
| kitchen | 0.002 | 1 | 0 / 1 / 1 / 1 / 2 | 1.0 / 1.00 / 1.18 | 1.00 / 1.00 |
| kitchen | 0.008 | 0 | 3 / 2 / 2 / 1 / 2 | 1.0 / 1.00 / 1.14 | 1.00 / 1.00 |
| kitchen | 0.008 | 1 | 0 / 2 / 2 / 2 / 1 | 1.0 / 1.00 / 1.13 | 1.00 / 1.00 |
| bonsai | 0.0006 | 0 | 2 / 2 / 2 / 1 / 1 | 1.0 / 1.00 / 1.06 | 1.00 / 1.00 |
| bonsai | 0.0006 | 1 | 0 / 1 / 1 / 1 / 1 | 1.0 / 1.00 / 1.06 | 1.00 / 1.00 |
| bonsai | 0.002 | 0 | 2 / 2 / 2 / 1 / 2 | 1.0 / 1.00 / 1.12 | 1.00 / 1.00 |
| bonsai | 0.002 | 1 | 0 / 2 / 2 / 2 / 1 | 1.0 / 1.00 / 1.12 | 1.00 / 1.00 |
| bonsai | 0.008 | 0 | 0 / 2 / 2 / 2 / 1 | 1.0 / 1.00 / 1.01 | 1.00 / 1.00 |
| bonsai | 0.008 | 1 | 0 / 2 / 2 / 2 / 2 | 1.0 / 1.00 / 1.01 | 1.00 / 1.00 |

<!-- results:end -->
