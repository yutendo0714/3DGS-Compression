# E070：共有の描画MLPで座標をそろえると、確率モデルのheadは移るか — E055のprobeを、公式の描画MLPの表現と、共有のセット＋FiLMの表現で比べる

- 作成：2026-12-08 11:44（目的・測り方・読み方は、この実験のrunを1本も回す前に固定） / 状態：事前登録
- 位置付け：
  - [E055](E055_transfer_probe.md)の事前に固定した分岐による、次の実験である。
    - 分岐の文言：「S2で(i)と読めた場合：座標を学ぶ段でそろえる形（共有の描画MLPを出発点にするなど、形3の延長）を次に事前登録する」。
    - E055は、12-08 11:24に(i)と読んだ。同じシーンでも、Scaffold-GSの段のseedだけを変えた表現へは、maskのheadが移らない（S2のρ −2.47。codecのseed違いのS1は0.95）。
  - 形3（共通の特徴空間）の土台は、次の2つの組み合わせである。
    - [E035](E035_shared_render.md)のS128：DL3DVの8シーンで学んだ共有の描画MLP。固定し、送らない。
    - [E042](E042_shared_render_film.md)：シーンごとのFiLM（送る）。
    - E042の段階Aで、関門のG42aが成り立った（A-S128Fの3シーンの平均30.588 dB、A0は30.546 dB）。
  - この表現では、特徴を読む1層目が全シーンで共通なので、特徴の空間は共通のはずである（E042の設計）。
    - ただし、FiLMは恒等から大きく動いた（γ − 1のRMSは0.34〜0.66）。
    - 確率モデルにとっての座標がそろうかは、まだ測っていない。
  - これは、段階Cの前提である。段階Cとは、共通の特徴空間の上で、送らない共有の確率モデルと辞書を使う形である。
    - E042のH42（段階B）が見るのは、レートと画質の非劣性だけである。
  - テーマの中での位置：
    - 12-08の見直しで、テーマの主な線はFCGS（[E069](E069_fcgs_dictionary.md)）に移った。
    - この実験は、COSAの側で「座標をそろえれば、共有の知識が移るか」に答え、COSAの線を段階Cへ続けるかを決める。
- 開発用のシーン：counter・kitchen・bonsai。λ0.002（E055の規則と同じ）。

## 方法

### 表現（2つの系 × Scaffold-GSの段のseed 2つ）

| 系 | 描画MLP | codec | 段のseed 0 | 段のseed 1 |
|---|---|---|---|---|
| U | 公式（シーンごとに学ぶ） | O0（公式のfloatのCOSA） | [E023](E023_orbit_heldout.md)のO0（既存） | **新規**：E055で学び直したScaffold-GSの段から、O0（3本） |
| S | S128（固定、送らない）＋シーンのFiLM（送る） | SBF（[`gsclab.models.cosa_shared_film`](../../src/gsclab/models/cosa_shared_film.py)） | E042の段階B（キューで順番待ち。λ0.002の3本） | **新規**：A-S128Fを`train.seed=1`で学び直し（3本）、そこからSBF（3本） |

- どれもλ0.002、codecのseed 0。設定は、E023のO0・E042の段階Bと同じ（`config/codec30k_mipnerf360.yaml`）。
- 変えるのは段のseedだけで、学び直しは`train.seed=1`（E055のS2と同じ）。
- A-S128Fの学び直しは、E042の段階Aと同じ設定である（S128を固定、FiLM、`data.data_device=cpu`。[`gsclab.models.scaffold_film`](../../src/gsclab/models/scaffold_film.py)）。
- U系をO0にするのは、S系のcodec（floatのCOSA＋FiLM）と種類をそろえるためである。
  - E055はO3（Orbit-T）で測った。
  - O0でも(i)が成り立つか（C70）を、同じ実験の中で確かめる。

### probe（[`gsclab.probes.transfer_aligned`](../../src/gsclab/probes/transfer_aligned.py)）

- E055のprobe（[`gsclab.probes.transfer`](../../src/gsclab/probes/transfer.py)）を、そのまま使う。入力・head・ビット・合わせ直しは同じで、違うのは対象と移す元だけである。
  - S系のr(f)は、そのrunの描画MLP（S128＋そのrunのFiLM）の応答である。
  - 確かめたこと（12-08。E042の試運転のSBFのrun、解像度1/4・600回）：SBFのrunを読み、SELFと移す計算が通る（GPUのピーク0.62 GiB）。
- 設定（対象は、各系の6本 = 3シーン × 段のseed 2つ）：
  - S2U・S2S：同じシーンの、もう一方の段のseedのrunから移す（元は1本）。
  - S3U・S3S：ほかの2シーンの、両方の段のseedのrunから移す（元は4本、各4万anchor）。
    - MSの形も出す（記述）：MLPだけ、MLPのブロック、DCAEの辞書のブロック、表を乱数のまま固定した辞書。
  - S1S（G70が成り立たないときだけ）：
    - SBFのcodecのseed 1のrunを、新しく3本回す（A-S128Fの段のseed 0から）。
    - そのうえで、codecのseedの間で移す（両向きの6本）。
- 報告は`outputs/E070/probe/`に置く。
- 集計は[`gsclab.analysis.transfer_aligned`](../../src/gsclab/analysis/transfer_aligned.py)で、このノートの表を書く。テストは`test_transfer_aligned_settings_pair_the_families_and_stage_seeds`と`test_transfer_aligned_readings_follow_the_note_s_rules`。

## 読み方（事前に固定）

- ρ = （台帳のmask − 移したhead）/（台帳のmask − SELF）。
  - 設定の対象で、それぞれを平均してから割る（E055と同じ）。
  - MSで、対象で合わせ直したものを使う。合わせ直しは、slotごとのバイアス10個で、約20バイトはビットに入れない。
  - 「小さい損」は、ρ ≥ 1/2。
- G70（共有のセットで座標がそろう）：ρ(S2S) ≥ 1/2。
- C70（前提：E055の(i)が、floatのcodecでも成り立つ）：ρ(S2U) < 1/2。
- H70（そろった空間で、別のシーンへも移る）：ρ(S3S) ≥ 1/2。
- 判定は、S2U・S2S・S3U・S3Sの24の対象が揃った時点で、1回だけ行う。外れ値は除外しない。
- その後（事前に固定）：
  - G70・C70・H70が成り立つ：段階Cを事前登録する。
    - 中身：共通の特徴空間の上で、DL3DVで学ぶ、送らない共有の確率モデル（まずmask）。
    - 比べる相手：送るシーンごとのモデル（台帳）。
  - G70・C70が成り立ち、H70が成り立たない：座標はそろうが、シーンの中身が違う（E055の(ii)にあたる）。
    - 学ぶシーンを増やす形を事前登録する（S128＋FiLMで学んだDL3DVのシーンから移す。E055のS4にあたる）。
  - G70が成り立ち、C70が成り立たない：E055の(i)は、floatのcodecでは再現しない。
    - G70の差を、共有のセットのせいとは言えない。そう記録する。
  - G70が成り立たない：S1Sのrunを回して読む。
    - ρ(S1S) ≥ 1/2：「共有のセット＋FiLMでは、確率モデルにとっての座標はそろわない」と記録する。
      - FiLMなしの形（E035のA-S128）は、記述で確かめる。
      - COSAの上で共有の知識を移す線は、この形では閉じる。テーマの主な線は、FCGS（E069）に置く。
    - ρ(S1S) < 1/2：「SBFでは、codecのseedの違いでもheadが移らない。この形では、座標を読めない」と記録する。
- 記述（判定に使わない）：
  - R1：各runのSELFの減り。
  - R2：すべてのheadのρと、対象ごとのρの幅。
  - R3：S3の形。
  - 各runのPSNRとバイト。
- ノイズについて：
  - ρは、対象の平均どうしの比である。E055では、S1が0.95、S2が−2.47と、境目から離れていた。
  - 境目の1/2の近く（0.4〜0.6）に来たときは、対象ごとのρの幅を添えて、境目の近くと書く。判定は変えない。

## 実行

- GPU：tmux `e070`、[`scripts/train/queue_E070.sh`](../../scripts/train/queue_E070.sh)。順は次のとおり。
  1. A-S128Fの段のseed 1（3本、各6.0 GB。E042の段階Aでは53〜75分）。
  2. そこからSBF（3本）。
  3. E055の段のseed 1から、O0（3本）。
  4. E042の段階Bの、λ0.002の3本を待つ。
  5. probe（S2U・S2S・S3U・S3S、GPU 1.5 GB）と集計。
  6. G70が成り立たなければ、S1Sのrun（3本）、probe（S1S）、集計。
- codecのGPUの取り分は、E042の段階Bと同じ（counter 7.8、kitchen 9.0、bonsai 9.6 GB）。止まったら、1.5 GB足して1回だけやり直す。
- 試運転は置かない。理由：
  - Scaffold-GSの段・SBF・O0は、どれも同じモジュールで本番を回したことがある（E042の試運転と段階A、E023）。
  - 新しいのは、段のseedの上書き（`train.seed=1`、E055と同じ）と、probeの対象だけである。
  - probeの関数は、SBFのrunで確かめた（方法）。
- 各codecのrunでは、台帳の成分の合計が`scene.bin`と一致すること（`gsclab.launch`）と、`decode_check`を確かめる。
- GPUの順番（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)）：E042とこの実験を、E051の後（E068・E046・E048の前）に置く。
  - 理由：E055の事前の分岐が、この実験を次にすると決めている。E042の段階Bのλ0.002の3本は、この実験の前提である。
  - E046・E048（各シーンのcodecの段と一緒に学ぶ共有の部品）は、E055の結果で設計が変わらない。順番だけ遅れる。
- 費用の見込み：新しいrunは9本（段3本・codec 6本）で、約20 GPU時間。E042のλ0.002の3本は、E042の予定のうちである。

## 経過（判定に使わない）

- 12-08 11:54:50、キューをtmux `e070`で始めた。GPUの取り分（E051の2本とE069で20.6 GB）が空くのを待っている。
- 2026-12-11 01:55:35、最初のjob（A-S128Fを`train.seed=1`で学び直す段、counter、6.0 GB）が始まった（[0fwwavv9](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0fwwavv9)）。E051のpart bが終わり、空いた枠に入った。
- 2026-12-11 20:20、マシンが02:37ごろに止まり、20:11ごろに再起動した。最初のjobは約2,800/15,000回で止まった。
  - ログを`logs/failed_runs/E070/scaffold15k_s128f_seed1_counter_reboot_201653.log`に写し、途中の出力のディレクトリを消した。キューのこの段は、途中で止まったrunを片づけないためである。
  - キュー（tmux `e070`）を20:18:27に入れ直した。いまはGPUの空きを待っている（E053のpart c・E069・E042が先）。設定は変えていない。
- 2026-12-13 08:49、E042の段階Bが08:44に終わって空いた枠に、最初のjob（A-S128Fの段のseed 1、counter、6.0 GB）が08:46:49に入った（[dchutclr](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/dchutclr)）。
  - 前提のE042の段階Bのλ0.002の3本は、そろっている（12-11〜12-12）。
- 2026-12-13 09:39、A-S128Fの段のseed 1（counter）が09:38:00に終わった（学習45分。W&Bの記録は揃っている）。記述（判定に使わない）：

  | 段 | PSNR | SSIM | LPIPS | anchor | FiLMのRMS（γ − 1, β：opacity / 共分散 / 色） |
  |---|---|---|---|---|---|
  | seed 1（この実験） | 28.796 | 0.9095 | 0.1944 | 261,114 | 0.58, 0.24 / 0.33, 0.64 / 0.65, 0.67 |
  | seed 0（E042） | 28.921 | 0.9101 | 0.1949 | 262,303 | 0.55, 0.24 / 0.36, 0.63 / 0.66, 0.70 |

  - PSNRは−0.125 dB、anchorの数はほぼ同じ（−0.5%）。FiLMの動きの大きさも、seedでほとんど変わらない。
  - 2本目（kitchen、6.0 GB）が09:38:31に始まった（[ws9gcyfh](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ws9gcyfh)）。
- 2026-12-13 11:03、A-S128Fの段のseed 1（kitchen）が11:02:12に終わった（学習82分。W&Bの記録は揃っている）。記述（判定に使わない）：

  | 段 | PSNR | SSIM | LPIPS | anchor | FiLMのRMS（γ − 1, β：opacity / 共分散 / 色） |
  |---|---|---|---|---|---|
  | seed 1（この実験） | 30.761 | 0.9259 | 0.1267 | 318,113 | 0.43, 0.23 / 0.39, 0.56 / 0.55, 0.65 |
  | seed 0（E042） | 30.800 | 0.9264 | 0.1260 | 316,768 | 0.45, 0.23 / 0.45, 0.57 / 0.58, 0.63 |

  - PSNRは−0.038 dB、anchorの数はほぼ同じ（+0.4%）。FiLMの動きの大きさは、counterと同じく、seedでほとんど変わらない。
  - 3本目（bonsai、6.0 GB）が11:02:42に始まった（[eblsza4l](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/eblsza4l)）。
- 2026-12-13 12:21、A-S128Fの段のseed 1（bonsai）が12:20:32に終わった（学習78分。W&Bの記録は揃っている）。これで、段のseed 1の3本（実行の手順1）がそろった。記述（判定に使わない）：

  | 段 | PSNR | SSIM | LPIPS | anchor | FiLMのRMS（γ − 1, β：opacity / 共分散 / 色） |
  |---|---|---|---|---|---|
  | seed 1（この実験） | 32.035 | 0.9451 | 0.1837 | 411,942 | 0.54, 0.23 / 0.36, 0.59 / 0.59, 0.60 |
  | seed 0（E042） | 32.044 | 0.9446 | 0.1842 | 409,173 | 0.53, 0.23 / 0.34, 0.59 / 0.62, 0.65 |

  - PSNRは−0.010 dB、anchorの数はほぼ同じ（+0.7%）。
  - 3シーンの平均：seed 1は30.531 dB、seed 0（E042）は30.588 dB（−0.058 dB）。anchorの数の差は、どのシーンも±1%以内。FiLMの動きの大きさは、3シーンとも、seedでほとんど変わらない。
  - 次は手順2（段のseed 1からのSBF、λ0.002の3本。counter 7.8 GB）で、GPUの空きを待っている（12:21。E069の2本とE071が14.5 GBを使っている）。
- 2026-12-13 12:33、手順2の1本目（SBF、counter、段のseed 1・codecのseed 0、λ0.002、7.8 GB）が12:32:27に始まった（[bg629pxb](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/bg629pxb)）。E071のjobが終わって空いた枠に入った。
- 2026-12-13 15:36、手順2の1本目（SBF、counter）が15:34:58に終わった（学習3.1時間。W&Bの記録は揃っている）。
  - 台帳の合計 = `len(scene.bin)` = 3,826,380 B。`decode_check`はOK（すべて半ステップ以内、maskは一致）。
  - 記述（判定に使わない）：

    | codecのrun（λ0.002、codecのseed 0） | PSNR | SSIM | LPIPS | バイト | anchor（maskの後） | 生きているoffset |
    |---|---|---|---|---|---|---|
    | 段のseed 1（この実験） | 29.209 | 0.9084 | 0.1999 | 3,826,380 | 152,678 | 481,065（18.4%） |
    | 段のseed 0（E042） | 29.180 | 0.9078 | 0.2006 | 3,836,625 | 152,695 | 477,866（18.2%） |

  - 段ではseed 1が0.125 dB低かったが、codecの後は+0.029 dB、バイトは−0.27%である。anchorとoffsetの数もほぼ同じ。
  - 成分で一番違うのは、anchorの潜在（+22,344 B、+12.7%）とfeat（−20,821 B、−1.2%）で、ほぼ打ち消し合う。
  - 2本目（kitchen、9.0 GB）が15:35:29に始まった（[feuidw2w](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/feuidw2w)）。
- 2026-12-13 19:14、手順2の2本目（SBF、kitchen）が19:12:27に終わった（学習3.6時間。W&Bの記録は揃っている）。
  - 台帳の合計 = `len(scene.bin)` = 3,871,261 B。`decode_check`はOK（すべて半ステップ以内、maskは一致）。
  - 記述（判定に使わない）：

    | codecのrun（λ0.002、codecのseed 0） | PSNR | SSIM | LPIPS | バイト | anchor（maskの後） | 生きているoffset |
    |---|---|---|---|---|---|---|
    | 段のseed 1（この実験） | 31.131 | 0.9211 | 0.1381 | 3,871,261 | 191,403 | 589,702（18.5%） |
    | 段のseed 0（E042） | 31.050 | 0.9208 | 0.1379 | 3,879,620 | 191,438 | 588,925（18.6%） |

  - +0.081 dB、バイトは−0.22%。anchorとoffsetの数はほぼ同じ。
  - counterと同じく、anchorの潜在が多く（+19,490 B、+7.7%）、featが少ない（−31,324 B、−2.0%）。2シーンとも同じ向きだが、まだ2本である。
  - 3本目（bonsai、9.6 GB）が19:12:58に始まった（[wn401vd0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wn401vd0)）。
- 2026-12-13 22:37、手順2の3本目（SBF、bonsai）が22:35:39に終わった（学習3.3時間。W&Bの記録は揃っている）。これで、段のseed 1からのSBFの3本（手順2）がそろった。
  - 台帳の合計 = `len(scene.bin)` = 3,261,524 B。`decode_check`はOK（すべて半ステップ以内、maskは一致）。
  - 記述（判定に使わない）：

    | codecのrun（λ0.002、codecのseed 0） | PSNR | SSIM | LPIPS | バイト | anchor（maskの後） | 生きているoffset |
    |---|---|---|---|---|---|---|
    | 段のseed 1（この実験） | 32.361 | 0.9425 | 0.1917 | 3,261,524 | 166,354 | 485,922（11.8%） |
    | 段のseed 0（E042） | 32.414 | 0.9424 | 0.1924 | 3,263,220 | 165,729 | 481,395（11.8%） |

  - −0.053 dB、バイトは−0.05%。anchorとoffsetの数はほぼ同じ。
  - counter・kitchenで見えた「anchorの潜在が多く、featが少ない」向きは、bonsaiにはない（anchorの潜在+0.03%、feat −0.69%）。
  - 3本をまとめると（段のseed 1 − seed 0）：PSNRは+0.029、+0.081、−0.053 dB（平均+0.019 dB）、バイトは−0.27%、−0.22%、−0.05%。段のseedを変えても、SBFのcodecの結果はほとんど変わらない。
  - 手順3の1本目（O0、counter、E055の段のseed 1から、λ0.002・codecのseed 0、7.8 GB）が22:36:10に始まった（[rc74a6qh](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rc74a6qh)）。
- 2026-12-14 01:11、手順3の1本目（O0、counter）が01:09:47に終わった（学習2.5時間。W&Bの記録は揃っている）。
  - 台帳の合計 = `len(scene.bin)` = 3,433,951 B。`decode_check`はOK（すべて半ステップ以内、maskは一致）。
  - 記述（判定に使わない）：

    | codecのrun（λ0.002、codecのseed 0） | PSNR | SSIM | LPIPS | バイト | anchor（maskの前 → 後） | 生きているoffset |
    |---|---|---|---|---|---|---|
    | 段のseed 1（E055の段から、この実験） | 29.551 | 0.9066 | 0.2085 | 3,433,951 | 296,626 → 141,817 | 321,667（10.8%） |
    | 段のseed 0（E023） | 29.459 | 0.9023 | 0.2180 | 3,199,910 | 302,688 → 135,745 | 272,353（9.0%） |

  - +0.092 dB、バイトは+7.31%。offsetの数は+18%（成分ではoffset +100,146 B、feat +89,450 B）。
  - O0では、段のseedでレートの点が大きく動いた。ただし、サイズをそろえた差（d = ΔPSNR − k·ln(バイトの比)、kは段のseed 0の曲線のλ0.002での傾き。[`two_seeds`](../../src/gsclab/analysis/two_seeds.py)と同じ）は+0.031 dBで、同じ曲線の近くにいる。
  - SBFの3本のd（同じ式、kはE042のSBFの曲線から）：counter +0.031、kitchen +0.083、bonsai −0.052 dB。counterでは、O0とSBFのdが同じ（+0.031 dB）。
  - 2本目（O0、kitchen、9.0 GB）が01:10:18に始まった（[0rtpdyma](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0rtpdyma)）。
- 2026-12-14 04:15、手順3の2本目（O0、kitchen）が04:12:14に終わった（学習2.9時間。W&Bの記録は揃っている）。
  - 台帳の合計 = `len(scene.bin)` = 3,556,118 B。`decode_check`はOK（すべて半ステップ以内、maskは一致）。
  - 記述（判定に使わない）：

    | codecのrun（λ0.002、codecのseed 0） | PSNR | SSIM | LPIPS | バイト | anchor（maskの前 → 後） | 生きているoffset |
    |---|---|---|---|---|---|---|
    | 段のseed 1（E055の段から、この実験） | 31.287 | 0.9215 | 0.1395 | 3,556,118 | 338,097 → 185,537 | 468,329（13.9%） |
    | 段のseed 0（E023） | 31.166 | 0.9172 | 0.1493 | 3,033,881 | 347,723 → 164,626 | 286,376（8.2%） |

  - +0.121 dB、バイトは+17.21%、生きているoffsetは+63.5%。サイズをそろえた差dは−0.073 dB（k = 1.223）。
  - 段のseedの効き方を、2つの系で並べる（段のseed 1 − seed 0。λ0.002・codecのseed 0。O3はE055のS2のrun）：

    | シーン | 段のanchor：U / S | O0：PSNR、バイト、offset | O3：PSNR、バイト、offset | SBF：PSNR、バイト |
    |---|---|---|---|---|
    | counter | −2.0% / −0.5% | +0.092 dB、+7.3%、+18% | +0.116 dB、+8.7%、+18% | +0.029 dB、−0.27% |
    | kitchen | −2.8% / +0.4% | +0.121 dB、+17.2%、+64% | +0.084 dB、+16.9%、+62% | +0.081 dB、−0.22% |
    | bonsai | −11.5% / +0.7% | （回っている） | +0.284 dB、+15.1%、+61% | −0.053 dB、−0.05% |

    - 公式の描画MLP（U）では、段のseedを変えると、codecの点が大きく動く（バイト+7〜+17%、生きているoffset +18〜+64%）。動き方は、O0とO3でほぼ同じ。
    - 共有のセット＋FiLM（S）では、段のanchorの数も、codecのバイトも、ほとんど動かない（anchor ±1%以内、バイト0.3%以内）。
    - 2つの段（`outputs/scaffold15k`とE055の段）は、設定・モジュール（`scaffold.train`）・COSAのコミットが同じで、違うのは`train.seed`だけである（config.yamlで確かめた）。
    - これはG70（probeで読む「座標がそろうか」）の判定ではない。表現の点の動きの記述である。
  - 3本目（O0、bonsai、9.6 GB）が04:12:45に始まった（[tzdpx923](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tzdpx923)）。
- 2026-12-14 07:28、手順3の3本目（O0、bonsai）が07:27:00に終わった（学習3.2時間。W&Bの記録は揃っている）。これで、この実験の新しいrun 9本（段3本・codec 6本）がそろった。
  - 台帳の合計 = `len(scene.bin)` = 2,935,609 B。`decode_check`はOK（すべて半ステップ以内、maskは一致）。
  - 記述（判定に使わない）：

    | codecのrun（λ0.002、codecのseed 0） | PSNR | SSIM | LPIPS | バイト | anchor（maskの前 → 後） | 生きているoffset |
    |---|---|---|---|---|---|---|
    | 段のseed 1（E055の段から、この実験） | 32.591 | 0.9420 | 0.1959 | 2,935,609 | 468,373 → 162,002 | 388,859（8.3%） |
    | 段のseed 0（E023） | 32.343 | 0.9363 | 0.2072 | 2,581,855 | 529,534 → 154,507 | 241,569（4.6%） |

  - +0.247 dB、バイトは+13.70%、生きているoffsetは+61.0%。サイズをそろえた差dは+0.059 dB（k = 1.465）。04:15の表のbonsaiのO0の欄は、この+0.247 dB、+13.7%、+61%である（O3は+0.284 dB、+15.1%、+61%）。
  - 3シーンのdをまとめると（段のseed 1 − seed 0）：
    - O0：+0.031、−0.073、+0.059 dB（平均+0.006 dB）。
    - SBF：+0.031、+0.083、−0.052 dB（平均+0.021 dB）。
    - どちらの系でも、段のseedでRDの曲線はほとんど動かない。公式の描画MLPでは、曲線の上の点（バイト+7〜+17%）が動く。共有のセット＋FiLMでは、点もほとんど動かない。
  - 手順5のprobe（S2U・S2S・S3U・S3S、GPU 1.5 GB）が07:27:31に始まった。終わったら、規則どおりG70・C70・H70を判定する。

## 結論

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.transfer_aligned` が自動生成。数はファイル全体に対する%）

probeの報告がまだない。

<!-- results:end -->
