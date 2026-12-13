# E043：新テーマの開発用の系を、2 seedで読み直す（seed 1を足す）

- 作成：2026-11-23 04:38（目的と判定の手順は、seed 1の結果を見る前に固定）。04:52にseedを2つに改めた（下） / 状態：事前登録
- 位置付け：
  - 2026-11-23のユーザーの指示（時間より正確さ。[RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §6）による。
  - 新テーマの系は、どれも開発用の3シーン（counter・kitchen・bonsai）× 3レート × **seed 0**の9 runで、参照（O3またはO0）と比べて判定する。効果の大きさは1%前後で、seedだけを変えた差（[E013](E013_orbit_g3.md)：PSNR ±0.03〜0.08 dB、サイズ±0.2〜3%）と同じくらいである。1本のseedの判定は、どちらの向きにも外れうる。
  - 各実験のseed 0の判定は、事前登録どおりに出して記録に残す。この実験は、seed 1を足し、2 seedの平均で同じ基準をもう一度当てる。
- 改め（2026-11-23 04:52、runはまだない）：最初の版（04:38）はseed 1・2を足す3 seedだった。ユーザーの指示で、seedは2つ（0・1）にした。

## 方法

- 系（seed 0は各実験のrun、seed 1が新規）：

  | 系 | 中身 | seed 0 | seed 1 |
  |---|---|---|---|
  | O3 | Orbit-T（参照） | E023 | [E039](E039_o3_seed_reference.md) |
  | O0 | 公式のfloat（参照） | E023 | **新規** |
  | OD | 辞書を融合した文脈に入れる | [E033](E033_dict_context.md) | **新規** |
  | OS・OSD | 特徴のスライス（辞書なし・あり） | [E037](E037_feature_slices.md) | **新規** |
  | PD | 共有の確率モデルと辞書（DL3DVで学び、送らない） | [E041](E041_shared_prior.md) | **新規** |
  | SB | 共有の描画MLP（S128） | [E038](E038_shared_render_codec.md) | **新規** |
  | SBF | 共有の描画MLP（S128）＋シーンごとのFiLM | [E042](E042_shared_render_film.md)の段階B | **新規** |

- seedは符号化の段だけを変える（`train.seed=1`）。Scaffold-GSの段（公式、E035のA-S128、E042のA-S128F）と、PDの共有の部品（E041の学習）は、seed 0のものを使う。
- 設定は、それぞれのseed 0の実験と同じ。開発用の3シーン × λ = 0.0006・0.002・0.008。
- 新規は、O0・OD・OS・OSD・PD・SB・SBFの7系 × 9 = 63 run（O3のseed 1の9 runはE039）。

## 判定の手順（事前固定）

- 2 seedの平均曲線：各シーン・各λの点（実bitstreamのバイト、PSNR・SSIM・LPIPS）を2 seedで平均し、3シーンの平均曲線を作る。BD-rateの関数は、各実験と同じ（PCHIP、共通区間）。
- 各仮説に、各実験と同じ閾値と向きを、2 seedの平均曲線で当てる：

  | 仮説 | 比較 | 基準 |
  |---|---|---|
  | H33 | OD vs O3 | PSNR BD ≤ −1%、SSIM・LPIPS ≤ 0 |
  | H37-S | OS vs O3 | PSNR BD ≤ −1%、SSIM・LPIPS ≤ 0 |
  | H37-D | OSD vs OS | PSNR BD ≤ −0.5%、SSIM・LPIPS ≤ 0 |
  | H41 | PD vs O3 | PSNR BD ≤ −1%、SSIM・LPIPS ≤ 0 |
  | H38 | SB vs O0 | PSNR BD ≤ +1% |
  | H42 | SBF vs O0 | PSNR BD ≤ +1% |

- 判定は、比べる2つの系のseed 1の9 runが揃った時点で行う。外れ値は除外しない。
- 結論の扱い：どの形を次に育てるか、最終の評価（10シーン）へ進めるかは、2 seedの判定で決める。seed 0の判定と2 seedの判定が食い違ったときは、両方を記録し、2 seedの判定に従う。

記述（判定に使わない）：

- seedごとのBD-rate（seed kの系 vs seed kの参照、k = 0・1）と、その差。
- O3の2つのseedのBD-rate（E039、何も変えないときの差）と並べる。
- シーンごとの2 seedのBD-rate。

## 実行

- 各系のseed 0の9 runが揃ってから回す。順番は[`configs/gpu_order.txt`](../../configs/gpu_order.txt)。
- 限界（この実験では測らない）：Scaffold-GSの段のseedと、PDの共有の部品を学ぶ段のseedによるばらつき。2 seedでは、seedの差は各点で1組しか見えない。
- キュー（2026-11-23 08:38、runはまだない）：系を3つの部分に分け、それぞれにGPUの順番を持たせる。各部分のseed 1が、同じ組のseed 0の実験のすぐ後に回るようにするため。
  - a（軸、外部の辞書）：PD。tmux `e043a`、[`queue_E043a.sh`](../../scripts/train/queue_E043a.sh)。
  - b（土台、形3）：O0・SB・SBF。tmux `e043b`、[`queue_E043b.sh`](../../scripts/train/queue_E043b.sh)。
  - c（シーンごとの辞書）：OD・OS・OSD。tmux `e043c`、[`queue_E043c.sh`](../../scripts/train/queue_E043c.sh)。
  - 手順は共通（[`seed1_E043.sh`](../../scripts/train/seed1_E043.sh)）。部分の中の系の順に、seed 0の9 runが揃った系から、seed 1の9 runを回す（λ0.002、0.008、0.0006の順、各3シーン）。
  - seed 1のrunは、seed 0のrunの`launch.json`から同じjobを作り直し、`train.seed`だけを1にする（[`gsclab.reseed`](../../src/gsclab/reseed.py)）。設定がseed以外で変わらないことを、仕組みで保証する。
    - seed 1は、その時点のコードで回る。各系のモジュール（とその親のモジュール）の挙動は、その系のseed 1が終わるまで変えない（数値が同じになる変更だけにする）。新しい形は、新しいモジュールか、既定で切れているフラグで足す。
  - メモリは各系のseed 0と同じ（O3の見積もり＋1 GB、落ちたら+1.5 GB）。
  - 次の系のseed 0を待つ間は、GPUの順番を取らない（`gsclab.gpuroom --idle`）。
  - GPUの順番：軸（E041、E045、E043のa、E039）→ 土台（E042、E038、E043のb、E044）→ シーンごとの辞書（E037、E043のc）。
- 経過：
  - 2026-11-24 16:53、part aで、PDのseed 0の9 run（E041）が揃い、PDのseed 1のrunがGPUの空きを待ち始めた。
  - 18:08ごろ、マシンが止まった（どのseed 1のrunも、まだ始まっていなかった。[研究ログ](../research_log/2026-11-25_outage_and_shared_prior_verdict.md)）。11-25 03:36に、3つの部分のキューを入れ直した。
  - 11-25 03:37、`gsclab.gpuroom`の競り合いの不具合で、part aより後ろのE047のpart aが、part aより先にGPUの空きを取った。03:44に止めて直した（研究ログ）。part aは、E045の次に空きを取る。
  - 05:56、part aの1本目（PDのseed 1、counter λ0.002）を始めた（7.8 GB。E039の1本目が終わって空いた分）。
  - 08:25、1本目が終わった（学習2.36時間、最大のGPUメモリ4.74 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9ncvr2px)）。台帳と`decode_check`が通った。同じ点の比べ（記述）：
    - PDのseed 1：29.514 dB / 3.131 MB。seed 0（E041）より、PSNRが+0.049 dB、サイズが−0.47%。O3のseed 1より、+0.030 dB・+1.61%（seed 0どうしでは+0.053 dB・+1.14%）。
    - latent：seed 1も、seed 0と同じくch 0・1だけを使う。O3はseedでこの点の潰れ方が変わった（2 → 0、E039）が、PDは変わらない。latentの確率モデルを共有して固定しているので、潰れ方は学ぶ段で決まる、という読みと合う。
    - 辞書の使われ方（[`dict_usage`](../../src/gsclab/probes/dict_usage.py)を足して測った。判定に使わない）：実質35.4項目（seed 0は8.9）、最上位の1項目の割合0.15（seed 0は0.36）、文脈のRMS比0.58（seed 0は0.50）。
      - 2つのseedの平均の注意の重なり（Bhattacharyya係数）は0.49。学ぶ段の6シーンの組の重なり（平均0.62、0.38〜0.81）より低い。この点では、どの項目を読むかが、シーンよりもrunで変わる。
      - 学ぶ段の6シーンとの重なりは0.76（seed 0は0.55）、共通の項目への重みは0.90（seed 0は0.98）。
  - 08:27、2本目（kitchen λ0.002）を始めた（9.0 GB）。
  - 11:16、2本目が終わった（学習2.79時間、最大のGPUメモリ4.85 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/j4qrrb1m)）。台帳と`decode_check`が通った。同じ点の比べ（記述）：
    - PDのseed 1：31.008 dB / 3.065 MB。seed 0より、PSNRが−0.123 dB、サイズが+0.22%（特徴は+54.0 KB、latentは−31.5 KB）。点ごとの揺れ（E040では0.13 dBまで）と同じくらいの大きさ。
    - latent：seed 0と同じく、ch 0・1だけを使う。
    - 辞書の使われ方（判定に使わない）：実質24.3項目（seed 0は30.6）、最上位の1項目の割合0.28（seed 0は0.14）、文脈のRMS比0.60（seed 0は0.63）。
      - 2つのseedの重なりは0.30（counterは0.49）。学ぶ段の6シーンとの重なりは0.64（seed 0は0.78）、共通の項目への重みは0.56（seed 0は0.95）。
      - 同じseedの、counterとkitchenの重なりは、seed 0で0.73、seed 1で0.35。λ0.002の2シーンでは、同じシーンの2つのseedより、同じseedの2つのシーンのほうが重なることがある。どの項目を読むかは、シーンの中身より、runごとに学ばれる部分（文脈をつくる層と特徴）で決まっているように見える。
  - 11:18、3本目（bonsai λ0.002）を始めた（9.6 GB）。
  - 14:10、3本目が終わった（学習2.84時間、最大のGPUメモリ5.74 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/s4db900z)）。台帳と`decode_check`が通った。同じ点の比べ（記述）：
    - PDのseed 1：32.125 dB / 2.543 MB。seed 0より、PSNRが−0.130 dB、サイズが−1.13%（anchorは2.4%少ない）。
    - latent：seed 0と同じく、ch 0・1だけを使う（3点とも同じ）。
    - 辞書の使われ方（判定に使わない）：実質98.7項目（seed 0は63.6）、最上位の1項目の割合0.05、文脈のRMS比1.16。2つのseedの重なりは0.90と高い。学ぶ段の6シーンとの重なりは0.88、共通の項目への重みは0.68。
    - λ0.002の3シーンで、同じシーンの2つのseedの重なりは0.49・0.30・0.90（平均0.56）。同じseedの3シーンの組の重なりは、seed 0で平均0.66（0.50〜0.74）、seed 1で平均0.58（0.35〜0.72）。
      - 平均では、seedを変えたときと、シーンを変えたときとで、重なりは同じくらいである。bonsaiだけは、2つのseedで同じ項目を読む。
      - 2本目の記録で「どの項目を読むかは、シーンの中身より、runごとに学ばれる部分で決まっている」と書いたのは、counterとkitchenの2点についてである。bonsaiは当てはまらない。
  - 14:11、4本目（counter λ0.008）を始めた（7.8 GB）。
  - 16:21、4本目が終わった（学習2.15時間、最大のGPUメモリ4.74 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rfek0c9s)）。台帳と`decode_check`が通った。同じ点の比べ（記述）：
    - PDのseed 1：28.156 dB / 1.061 MB。seed 0より、PSNRが−0.111 dB、サイズが−0.92%（anchorは4.1%少ない）。
    - O3のseed 0より+0.390 dB・−2.77%（seed 0のPDは+0.501 dB・−1.87%）。O3のseed 0のこの点が低い、という読みと合う（O3のseed 1のこの点は、E039の順番待ち）。
    - latent：ch 0・1だけ（4点とも同じ）。
    - 辞書の使われ方（判定に使わない）：実質6.9項目（seed 0は37.3）、最上位の1項目の割合0.52、文脈のRMS比0.60。2つのseedの重なりは0.17と低い。学ぶ段の6シーンとの重なりは0.44、共通の項目への重みは0.18（seed 0は0.84・0.94）。このrunは、学ぶ段のシーンがあまり使わない、少数の項目に集まった。
  - 16:23、5本目（kitchen λ0.008）を始めた（9.0 GB）。
  - 18:54、5本目が終わった（学習2.49時間、最大のGPUメモリ4.85 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/xessjhpy)）。台帳と`decode_check`が通った。同じ点の比べ（記述）：
    - PDのseed 1：29.096 dB / 0.925 MB。seed 0より、PSNRが−0.121 dB、サイズが−3.01%（anchorは5.2%少ない）。
    - latent：ch 0・1だけ（5点とも同じ）。
    - 辞書の使われ方（判定に使わない）：実質32.8項目（seed 0は68.9）、最上位の1項目の割合0.11、文脈のRMS比0.87。2つのseedの重なりは0.50。学ぶ段の6シーンとの重なりは0.68、共通の項目への重みは0.82。
  - 18:56、6本目（bonsai λ0.008）を始めた（9.6 GB）。
  - 21:32、6本目が終わった（学習2.57時間、最大のGPUメモリ5.75 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/t6np8k8y)）。台帳と`decode_check`が通った。同じ点の比べ（記述）：
    - PDのseed 1：30.003 dB / 0.903 MB。seed 0より、PSNRが−0.161 dB、サイズが−4.08%（anchorは5.8%少ない）。
    - λ0.008の3点では、PDのseed 1は、seed 0よりanchorが4.1〜5.8%少ない（少しだけ強く刈り込む）。
    - latent：ch 0・1だけ（6点とも同じ）。
    - 辞書の使われ方（判定に使わない）：実質70.7項目（seed 0は49.7）、文脈のRMS比1.08。2つのseedの重なりは0.90（bonsaiはλ0.002でも0.90）。
      - 同じシーンの2つのseedの重なりは、counter 0.49・0.17、kitchen 0.30・0.50、bonsai 0.90・0.90（λ0.002・λ0.008）。bonsaiだけが、seedをまたいで同じ項目を読む。bonsaiは、実質の項目がいちばん多いシーンでもある。
      - λ0.008の3シーンの組の重なりは、seed 0で平均0.80、seed 1で平均0.41。
  - 21:33、7本目（counter λ0.0006）を始めた（7.8 GB）。
  - 23:45、7本目が終わった（学習2.17時間、最大のGPUメモリ4.73 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/a3w09uex)）。台帳と`decode_check`が通った（位置のスケールの最大誤差は0.499）。同じ点の比べ（記述）：
    - PDのseed 1：29.789 dB / 5.652 MB。seed 0より、PSNRが−0.058 dB、サイズが−0.34%（anchorは0.6%少ない）。
    - latent：ch 0・1だけ（7点とも同じ）。
    - 辞書の使われ方（判定に使わない）：実質26.9項目（seed 0は21.8）、文脈のRMS比0.41。2つのseedの重なりは0.97。counterでも、λ0.0006ではseedをまたいで同じ項目を読む（λ0.002で0.49、λ0.008で0.17）。
  - 23:47、8本目（kitchen λ0.0006）を始めた（9.0 GB）。
  - 11-26 02:26、8本目が終わった（学習2.63時間、最大のGPUメモリ4.84 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/xnusv42b)）。05:39、9本目（bonsai λ0.0006）が終わった（3.17時間、5.74 GiB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tv4pfs6d)）。台帳と`decode_check`は2本とも通った。part aのキューが終わった（記録は11-27 14:20にまとめて書いた）。
    - kitchen λ0.0006：31.555 dB / 6.125 MB。seed 0より−0.232 dB・−0.39%。bonsai λ0.0006：32.942 dB / 5.047 MB。seed 0より+0.002 dB・−0.48%。
    - latent：PDの18本すべてで、ch 0・1だけを使う。
    - 辞書の使われ方（判定に使わない）：kitchen λ0.0006は実質24.8項目（seed 0は3.8）、bonsai λ0.0006は58.0項目（seed 0は21.5）。
    - 同じ点の2つのseedの重なり（9点）：counter 0.97・0.49・0.17、kitchen 0.08・0.30・0.50、bonsai 0.47・0.90・0.90（λ0.0006・0.002・0.008の順）。0.08〜0.97に広がり、決まったシーンやレートの並びはない。
      - 11-25に「bonsaiだけが、seedをまたいで同じ項目を読む」と書いたのは、λ0.002と0.008の2点についてだった。λ0.0006のbonsaiは0.47で、当てはまらない（11-27 14:20に気づいた）。
- 11-26 05:40、part aが終わり、PDのseed 1が9本揃った。O3のseed 1（E039）は11-27 02:50に揃った。H41を2 seedで読み直した（11-27 14:20。下の「結果」）。

- 2026-11-29 16:48、GPUの順番で、part c（OD・OS・OSDのseed 1）を、E037の次（E046・E048の前）に移した（共有の確率モデルの得は、送らずに済む確率モデル（39 KB、ファイルの0.7〜4%）の分だけで、合い方が完全でもBD-rateで約−2%（約+0.02 dB）が上限。E050では合い方はシーンごとのものより悪かった。E037・E049は文脈の情報を足す形で、E034が見た余地の一番大きい側にある。[研究ログ](../research_log/2026-11-29_geo_context_verdict.md)）。ODのseed 1は、すぐに回せる。OS・OSDのseed 1は、E037のseed 0を待つ。
- 12-02 09:01、part cの1本目（ODのseed 1、counter λ0.002）を始めた（7.8 GB）。E052のキューが09:00に終わって空いた枠に、GPUの順番どおり入った。
  - 12-02 08:52〜12-03 08:55、作業のセッションが切れて、記録していなかった。キューは止まらず、失敗したrunはない。12-03 09:01に、終わった時刻（`results.json`の時刻）を添えて、下にまとめて書いた。
  - 8本が終わった。どれも台帳と`decode_check`が通った（全streamで半ステップ以内、maskは一致）。同じ点の比べ（記述。H33の2 seedの判定は9本が揃ってから）：

      | 終わり | シーン | λ | 時間 h | ODのseed 1：PSNR / MB | vs ODのseed 0（PSNR / サイズ） | vs O3のseed 1（同じサイズでの差 dB） | 参考：seed 0どうしのOD vs O3 | W&B |
      |---|---|---|---|---|---|---|---|---|
      | 12-02 11:42 | counter | 0.002 | 2.70 | 29.530 / 3.085 | +0.062 / −0.13% | +0.045 | +0.063 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ua9w3vc0) |
      | 12-02 14:46 | kitchen | 0.002 | 3.04 | 31.056 / 2.948 | −0.111 / −0.50% | +0.029 | −0.016 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/npmgjldm) |
      | 12-02 18:19 | bonsai | 0.002 | 3.53 | 32.299 / 2.507 | −0.026 / −0.79% | −0.000 | −0.034 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9i8aj7hi) |
      | 12-02 20:54 | counter | 0.008 | 2.56 | 28.199 / 1.118 | −0.104 / +2.20% | −0.203 | +0.534 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/wv934cl7) |
      | 12-02 23:27 | kitchen | 0.008 | 2.52 | 29.445 / 0.966 | −0.013 / −0.67% | +0.014 | +0.098 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tvf4or9j) |
      | 12-03 02:41 | bonsai | 0.008 | 3.21 | 30.486 / 0.951 | −0.004 / −0.81% | −0.040 | +0.060 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ca1dxta2) |
      | 12-03 05:15 | counter | 0.0006 | 2.55 | 29.904 / 5.559 | +0.039 / −0.48% | +0.047 | +0.030 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/e9l9774i) |
      | 12-03 08:35 | kitchen | 0.0006 | 3.29 | 31.610 / 5.987 | −0.068 / −0.63% | −0.036 | −0.116 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/b51ayiw0) |

    - 同じサイズでの差のkは、比べる側のO3の、同じseedの曲線の傾き。学習の時間は、始めから`results.json`まで。
    - ODのseed 1 vs O3のseed 1は、8点で−0.203〜+0.047 dB（平均−0.018 dB、8点のうち4点が正）。seed 0どうし（同じ8点）では平均+0.077 dBだったが、その大きい側は、O3のseed 0の崩れた点（counter λ0.008の+0.534）である。
    - counter λ0.008は、seed 1ではODのほうが低い（−0.203 dB、特徴が+41.4 KB）。
  - 12-03 08:37に、9本目（bonsai λ0.0006）を始めた（9.6 GB）。
  - 12-03 12:11、9本目が終わった（学習3.56時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/awv2m5w5)。台帳と`decode_check`が通った）。
    - 32.956 dB / 4.871 MB。ODのseed 0より、PSNRが−0.010 dB、サイズが−0.15%。O3のseed 1との同じサイズでの差は−0.078 dB（seed 0どうしでは−0.051 dB）。
    - part cのODのseed 1が、9本揃った（12:12）。H33を2 seedで判定した（下の「結果」）。OS・OSDのseed 1は、E037のseed 0の9本ずつを待つ。
- 12-04 02:44、E037のOSのseed 0が9本揃ったので（02:14）、part cがOSのseed 1を始めた（02:18:35に始めると記録し、1本目のcounter λ0.002は、GPUの空きができた02:32:57に7.8 GBで始まった。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/a9v3f268)）。OSDのseed 1は、E037のOSDのseed 0の最後の1本（bonsai λ0.0006、02:16に開始）を待つ。
- 12-04 06:13、OSのseed 1の1本目（counter λ0.002）が06:08に終わった（学習3.59時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/a9v3f268)。台帳と`decode_check`が通った。記述）。
  - 29.477 dB / 3.042 MB。OSのseed 0より、PSNRが−0.016 dB、サイズが−0.50%。O3のseed 1との同じサイズでの差は+0.005 dB（seed 0どうしでは+0.101 dB）。
  - O3のseed 1とのstreamの差：特徴 +62.2 KB、latent −95.1 KB、確率モデル +2.2 KB、合計 −39.8 KB。
  - 06:11に、2本目（kitchen λ0.002）を始めた（9.0 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qwoge7s6)）。
- 12-04 08:53、OSのseed 1の2本目（kitchen λ0.002）が08:40に終わった（学習2.48時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qwoge7s6)。台帳と`decode_check`が通った。記述）。
  - 30.968 dB / 2.908 MB。OSのseed 0より、PSNRが−0.172 dB、サイズが−0.41%。O3のseed 1との同じサイズでの差は−0.043 dB（seed 0どうしでは−0.024 dB）。
  - O3のseed 1とのstreamの差：特徴 +70.0 KB、latent −147.5 KB、確率モデル +2.2 KB、合計 −46.8 KB。
  - 08:46に、3本目（bonsai λ0.002）を始めた（9.6 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/z5t7kzvs)）。
- 12-04 11:01、OSのseed 1の3本目（bonsai λ0.002）が10:57に終わった（学習2.19時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/z5t7kzvs)。台帳と`decode_check`が通った。記述）。
  - 32.282 dB / 2.474 MB。OSのseed 0より、PSNRが+0.018 dB、サイズが+0.27%。O3のseed 1との同じサイズでの差は+0.001 dB（seed 0どうしでは−0.060 dB）。
  - O3のseed 1とのstreamの差：特徴 +105.4 KB、latent −153.7 KB、確率モデル +2.2 KB、合計 −38.0 KB。
  - OSのseed 1のλ0.002の3点（counter・kitchen・bonsai）で、O3のseed 1との同じサイズでの差は+0.005・−0.043・+0.001 dB。
  - 11:02に、4本目（counter λ0.008）を始めた（7.8 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/b43qoqlh)）。
- 12-04 12:29、OSのseed 1の4本目（counter λ0.008）が12:23に終わった（学習1.35時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/b43qoqlh)。台帳と`decode_check`が通った。記述）。
  - 28.254 dB / 1.069 MB。OSのseed 0より、PSNRが−0.018 dB、サイズが+0.03%。O3のseed 1との同じサイズでの差は−0.101 dB（seed 0どうしでは+0.538 dB。O3のseed 0がこの点で崩れていたため）。
  - O3のseed 1とのstreamの差：特徴 +39.4 KB、latent −71.2 KB、確率モデル +2.2 KB、合計 −7.5 KB。
  - 12:25に、5本目（kitchen λ0.008）を始めた（9.0 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9p0543cr)）。
- 12-04 14:10、OSのseed 1の5本目（kitchen λ0.008）が14:03に終わった（学習1.64時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9p0543cr)。台帳と`decode_check`が通った。記述）。
  - 29.309 dB / 0.948 MB。OSのseed 0より、PSNRが−0.027 dB、サイズが+1.34%。O3のseed 1との同じサイズでの差は−0.096 dB（seed 0どうしでは+0.039 dB）。
  - O3のseed 1とのstreamの差：特徴 +36.4 KB、latent −57.2 KB、確率モデル +2.2 KB、合計 −9.9 KB。
  - 14:05に、6本目（bonsai λ0.008）を始めた（9.6 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/o1hsswi9)）。
- 12-04 14:10〜12-06 03:03、作業のセッションが切れて、記録していなかった。12-06 03:11に、終わった時刻（`results.json`の時刻）を添えて書いた。どれも台帳と`decode_check`が通った。

    | 終わり | 系 | シーン | λ | 時間 h | PSNR / MB | vs 同じ系のseed 0（PSNR / サイズ） | vs O3のseed 1（同じサイズでの差 dB） | W&B |
    |---|---|---|---|---|---|---|---|---|
    | 12-04 15:58 | OS | bonsai | 0.008 | 1.88 | 30.432 / 0.942 | +0.002 / −0.41% | −0.075 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/o1hsswi9) |
    | 12-04 17:18 | OS | counter | 0.0006 | 1.32 | 29.880 / 5.537 | +0.019 / −0.35% | +0.026 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tam4al2m) |
    | 12-04 18:44 | OS | kitchen | 0.0006 | 1.37 | 31.466 / 6.017 | −0.326 / +1.03% | −0.184 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zd0v7tnb) |
    | 12-04 20:37 | OS | bonsai | 0.0006 | 1.77 | 32.945 / 4.808 | −0.010 / +0.13% | −0.075 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/whua35wh) |
    | 12-04 22:07 | OSD | counter | 0.002 | 1.48 | 29.512 / 3.035 | +0.041 / −0.54% | +0.041（OSのseed 1より+0.036） | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tnh78hjc) |
    | 12-04 23:54 | OSD | kitchen | 0.002 | 1.75 | 30.978 / 2.919 | −0.178 / −0.09% | −0.037（OSのseed 1より+0.006） | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8snrt4hh) |

  - OSのseed 1が9本揃った（12-04 20:37）。H37-Sを2 seedで判定した（下の「結果」）。
  - OS kitchen λ0.0006 seed 1は、seed 0より0.326 dB低い（学習の終わりの崩れと見られる。記述）。
  - 12-05 01:19ごろ、マシンが止まった（原因は分からない。ログの最後の書き込みは01:19:28、次の起動は12-06 03:02）。OSDのseed 1の3本目（bonsai λ0.002、12-05 00:00に開始）は、最後の評価のところで止まった。12-06 03:04にキューを入れ直し、このrunはやり直す。
- 12-06 06:24、OSDのseed 1の3本目（bonsai λ0.002）のやり直しが、06:16に終わった（03:10:27に開始。台帳と`decode_check`が通った）。

    | 終わり | 系 | シーン | λ | 時間 h | PSNR / MB | vs 同じ系のseed 0（PSNR / サイズ） | vs O3のseed 1（同じサイズでの差 dB） | W&B |
    |---|---|---|---|---|---|---|---|---|
    | 12-06 06:16 | OSD | bonsai | 0.002 | 3.10 | 32.260 / 2.481 | −0.019 / −0.38% | −0.025（OSのseed 1より−0.026） | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3yxekhqx) |

  - 3.10時間は、12-04のOSDの2本（1.48・1.75時間）より長い。
    - 横でE053のGMのrunが回っていて、速さは1.6〜3.6 it/sの間で変わった。
    - 05:27まで、私の待機用のスクリプトのawkが、CPUを1コア使い続けていた。止めた後も、しばらく約2 it/sのままだったので、これが遅れの主な原因かは分からない。
  - 06:18:03に、4本目（counter λ0.008）を始めた（7.8 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/olrtb5mt)）。
- 12-06 08:39、OSDのseed 1の4本目（counter λ0.008）が08:31に終わった（台帳と`decode_check`が通った）。

    | 終わり | 系 | シーン | λ | 時間 h | PSNR / MB | vs 同じ系のseed 0（PSNR / サイズ） | vs O3のseed 1（同じサイズでの差 dB） | W&B |
    |---|---|---|---|---|---|---|---|---|
    | 12-06 08:31 | OSD | counter | 0.008 | 2.23 | 28.267 / 1.066 | +0.078 / −0.72% | −0.085（OSのseed 1より+0.016） | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/olrtb5mt) |

  - 08:33:03に、5本目（kitchen λ0.008）を始めた（9.0 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qsocmsjc)）。
- 12-06 11:21、OSDのseed 1の5本目（kitchen λ0.008）が11:16に終わった（台帳の成分の合計 = `scene.bin`の954,892 B、`decode_check`が通った）。

    | 終わり | 系 | シーン | λ | 時間 h | PSNR / MB | vs 同じ系のseed 0（PSNR / サイズ） | vs O3のseed 1（同じサイズでの差 dB） | W&B |
    |---|---|---|---|---|---|---|---|---|
    | 12-06 11:16 | OSD | kitchen | 0.008 | 2.72 | 29.330 / 0.955 | −0.043 / +0.17% | −0.085（OSのseed 1より+0.010） | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qsocmsjc) |

  - 11:17:44に、6本目（bonsai λ0.008）を始めた（9.6 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/bjn2zj9z)）。
- 12-06 14:46、OSDのseed 1の6本目（bonsai λ0.008）が14:42に終わった（台帳の成分の合計 = `scene.bin`の949,051 B、`decode_check`が通った）。

    | 終わり | 系 | シーン | λ | 時間 h | PSNR / MB | vs 同じ系のseed 0（PSNR / サイズ） | vs O3のseed 1（同じサイズでの差 dB） | W&B |
    |---|---|---|---|---|---|---|---|---|
    | 12-06 14:42 | OSD | bonsai | 0.008 | 3.41 | 30.288 / 0.949 | −0.076 / +0.39% | −0.234（OSのseed 1より−0.159） | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/bjn2zj9z) |

  - 14:44:00に、7本目（counter λ0.0006）を始めた（7.8 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ubfh9awz)）。
- 12-06 17:13、OSDのseed 1の7本目（counter λ0.0006）が17:06に終わった（台帳の成分の合計 = `scene.bin`の5,558,041 B、`decode_check`が通った）。

    | 終わり | 系 | シーン | λ | 時間 h | PSNR / MB | vs 同じ系のseed 0（PSNR / サイズ） | vs O3のseed 1（同じサイズでの差 dB） | W&B |
    |---|---|---|---|---|---|---|---|---|
    | 12-06 17:06 | OSD | counter | 0.0006 | 2.36 | 29.865 / 5.558 | +0.622 / +0.57% | +0.008（OSのseed 1より−0.018） | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ubfh9awz) |

  - seed 0との+0.622 dBは、seed 0のこの点（29.243 dB）が、学習の最後の5,000回で崩れた点だったため（E037）。seed 1は崩れず、OS・O3のseed 1と同じくらいである。
  - `decode_check`の位置のスケールの最大誤差は、表示で0.501 step。許容（0.5 + 1e-3、浮動小数の誤差の分）の中で、E053でも3回あった。
  - 17:07:32に、8本目（kitchen λ0.0006）を始めた（9.0 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/bzhhy6hc)）。
- 12-06 19:59、OSDのseed 1の8本目（kitchen λ0.0006）が19:54に終わった（台帳の成分の合計 = `scene.bin`の5,969,441 B、`decode_check`が通った）。

    | 終わり | 系 | シーン | λ | 時間 h | PSNR / MB | vs 同じ系のseed 0（PSNR / サイズ） | vs O3のseed 1（同じサイズでの差 dB） | W&B |
    |---|---|---|---|---|---|---|---|---|
    | 12-06 19:54 | OSD | kitchen | 0.0006 | 2.77 | 31.596 / 5.969 | −0.145 / +0.71% | −0.047（OSのseed 1より+0.136） | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/bzhhy6hc) |

  - OSのseed 1より+0.136 dBなのは、OSのseed 1のこの点（31.466 dB）が、seed 0より0.326 dB低い点だったため（上の12-06 03:11の記録）。
  - 19:55:28に、9本目（最後、bonsai λ0.0006）を始めた（9.6 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/k7pc0yby)）。終わったら、H37-D（OSD vs OS）を2 seedで判定する。
- 12-06 23:23、OSDのseed 1の9本目（bonsai λ0.0006）が23:18に終わり（台帳の成分の合計 = `scene.bin`の4,821,173 B、`decode_check`が通った）、part cのキューが23:19に終わった。

    | 終わり | 系 | シーン | λ | 時間 h | PSNR / MB | vs 同じ系のseed 0（PSNR / サイズ） | vs O3のseed 1（同じサイズでの差 dB） | W&B |
    |---|---|---|---|---|---|---|---|---|
    | 12-06 23:18 | OSD | bonsai | 0.0006 | 3.38 | 33.023 / 4.821 | −0.003 / +0.01% | +0.001（OSのseed 1より+0.076） | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/k7pc0yby) |

  - OSDのseed 1が9本揃った。H37-Dを2 seedで判定した（下の「結果」）。
  - 空いたGPUの枠は、GPUの順番どおり、E058の最初のjob（23:21:16）に回った。
- 2026-12-13 09:04、part bのGPUの順番を、E071のすぐ後に動かした（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)）。判定の手順は変えない。
  - 理由：SBFのseed 0（E042の段階B）が12-13 08:44にそろった。この実験の規則は、各部分のseed 1を、同じ組のseed 0の実験のすぐ後に回すことである。
  - O0のseed 1（part bの最初の系）は、形3の2 seedの判定（この実験のH42、E044のH44、[E072](E072_shared_render_own_opacity.md)のH72）の参照でもある。
  - part bのキュー（tmux `e043b`）は12-11 20:22から動いていて、O0のseed 1の1本目のGPUの空きを待っている。SBのseed 0（E038）はまだないので、O0の次はSBFのseed 1になる。

## 結果

- **H41（PD vs O3）、2 seedの判定：不成立**（11-27 14:20）。2 seedの平均曲線で、PSNR +5.40%、SSIM +5.39%、LPIPS +6.19%（基準はPSNR ≤ −1%、SSIM・LPIPS ≤ 0）。seed 0では+2.76%（E041の判定）、seed 1では+8.52%。seed 0の判定（不成立）と食い違わない。
  - PDのseed 1は、seed 0より、9点のうち7点でPSNRが下がった（−0.232〜+0.049 dB）。O3のseed 1は、seed 0より3シーンの平均曲線で−0.24%（E039）。
- **H33（OD vs O3）、2 seedの判定：成立**（12-03 12:18）。2 seedの平均曲線で、PSNR −2.29%、SSIM −1.93%、LPIPS −1.51%（基準はPSNR ≤ −1%、SSIM・LPIPS ≤ 0）。seed 0は−3.30%（E033の判定）、seed 1は−0.94%。
  - 強さ（判定の後に測った記述。H33の基準には入っていない）：BD-PSNRは+0.025 dB（seed 0 +0.054、seed 1 −0.004）。18点の対応のある比べは+0.019 ± 0.035 dB（18点のうち9点が正、drop-oneの最小−0.011）で、seedの揺れを踏まえた規則（平均 > 2 SE、かつdrop-oneの最小 > 0）は満たさない。
  - O3の崩れた1点（counter λ0.008 seed 0、学習の最後の5,000回で崩れた点）を除くと、−0.011 ± 0.018 dB（17点のうち8点が正）。H47と同じく、BD-rateの得は、その1点が運んでいる（除いた値は判定に使わない）。
  - streamの差（O3との差、seed 1の9点の平均）：特徴 −3.0 KB（点ごとに−34.2〜+41.4 KB）、latent −1.6 KB、確率モデル +6.0 KB（シーンごとに送る辞書）、合計 +0.8 KB。seed 0では、特徴 +2.5 KB、合計 +6.5 KB。
- **H37-S（OS vs O3）、2 seedの判定：不成立**（12-06 03:11。OSのseed 1は12-04 20:37に揃った）。2 seedの平均曲線で、PSNR −0.78%、SSIM −2.89%、LPIPS −3.28%（基準はPSNR ≤ −1%、SSIM・LPIPS ≤ 0）。seed 0は−2.41%（E037の判定、成立）、seed 1は+1.29%。
  - 強さ（判定の後に測った記述）：18点の対応のある比べは+0.004 ± 0.035 dB（9/18が正、drop-oneの最小−0.027）、seed 1だけでは−0.060 ± 0.022 dB（3/9）。BD-PSNRは+0.008 dB。
  - seed 0の成立は、O3のseed 0の崩れた点（counter λ0.008）が運んでいた（E037の結論の読みどおり）。seed 1では、OSはO3より悪い向きである。
- **H37-D（OSD vs OS）、2 seedの判定：不成立**（12-06 23:23。OSDのseed 1は23:18に揃った）。2 seedの平均曲線で、PSNR −0.94%、SSIM +0.03%、LPIPS −0.68%（基準はPSNR ≤ −0.5%、SSIM・LPIPS ≤ 0。SSIMが0を超えた）。
  - seed 0は−2.06% / −0.40% / −1.46%（E037の判定、成立）、seed 1は+0.85% / +0.25% / +0.87%。seed 0の判定（成立）と食い違うので、両方を記録し、事前の規則どおり2 seedの判定（不成立）に従う。
  - シーンごとの2 seedのBD-rate（PSNR / SSIM / LPIPS）：counter −10.25% / −3.91% / −3.38%、kitchen −0.24% / +0.53% / +1.15%、bonsai +2.15% / +0.74% / +0.60%。
  - 強さ（判定の後に測った記述。H37-Dの基準には入っていない）：
    - BD-PSNRは−0.012 dB（seed 0 −0.021、seed 1 −0.002）。シーンごとに、counter −0.011、kitchen +0.011、bonsai −0.027 dB。
    - 18点の対応のある比べ（kはOSの曲線）は−0.037 ± 0.037 dB（10/18が正、drop-oneの最小−0.047・最大−0.003）。seedの揺れを踏まえた規則（平均 > 2 SE、かつdrop-oneの最小 > 0）は、どちらの向きにも満たさない。seed 1だけでは+0.009 ± 0.027 dB（6/9）。
    - OSDのseed 0の崩れた点（counter λ0.0006、OSより−0.614 dB。E037）を除くと、−0.003 ± 0.016 dB（17点のうち10点が正。判定には使わない）。
  - 読み：
    - PSNRのBD-rate（−0.94%）は、counterの−10.25%が運んでいる。
      - counterの2 seedの平均曲線では、OSDの上端の点が、seed 0の崩れた点を含むため低い（OSD 29.554 dB、OS 29.870 dB）。
      - E037で書いた計算の作り物と同じ形である。共通のPSNRの区間が狭まり、残りの区間のPCHIPの形の差で、OSDが良く見える。
    - 同じサイズでの比べとBD-PSNRは、OSDがOSとほぼ同じか少し下を指す。スライスで問い合わせる辞書（シーンごとに送る）の得は、2 seedでも見えない。
- ほかの仮説（H38・H42）は、part bのseed 1（O0・SB・SBF）が揃ってから。

<!-- results:start -->
### 集計（`python -m gsclab.analysis.two_seeds` が自動生成。開発用の3シーン × 3レート）

| 系 | seed 0 | seed 1 |
|---|---|---|
| O0 | 9/9 | 0/9 |
| O3 | 9/9 | 9/9 |
| OD | 9/9 | 9/9 |
| OS | 9/9 | 9/9 |
| OSD | 9/9 | 9/9 |
| PD | 9/9 | 9/9 |
| SB | 0/9 | 0/9 |
| SBF | 0/9 | 0/9 |
| SBP | 0/9 | 0/9 |
| P | 9/9 | 9/9 |
| G | 9/9 | 9/9 |
| GM | 9/9 | 9/9 |
| GD | 9/9 | 9/9 |
| PD24 | 0/9 | 0/9 |
| P24 | 0/9 | 0/9 |
| AD | 1/9 | 0/9 |
| A | 0/9 | 0/9 |
| GDN | 9/9 | 9/9 |
| GDb | 0/9 | 0/9 |
| GMb | 0/9 | 0/9 |

| 仮説 | 比較 | 基準（PSNR BD） | seed 0：PSNR / SSIM / LPIPS | seed 1 | 2 seedの平均曲線 | 2 seedの判定 |
|---|---|---|---|---|---|---|
| H33 | OD vs O3 | ≤ -1%、SSIM・LPIPS ≤ 0 | -3.30% / -3.11% / -2.35% | -0.94% / -0.82% / -0.62% | -2.29% / -1.93% / -1.51% | **成立** |
| H37-S | OS vs O3 | ≤ -1%、SSIM・LPIPS ≤ 0 | -2.41% / -4.15% / -4.17% | +1.29% / -1.65% / -2.32% | -0.78% / -2.89% / -3.28% | **不成立** |
| H37-D | OSD vs OS | ≤ -0.5%、SSIM・LPIPS ≤ 0 | -2.06% / -0.40% / -1.46% | +0.85% / +0.25% / +0.87% | -0.94% / +0.03% / -0.68% | **不成立** |
| H41 | PD vs O3 | ≤ -1%、SSIM・LPIPS ≤ 0 | +2.76% / +3.14% / +4.22% | +8.52% / +7.72% / +8.21% | +5.40% / +5.39% / +6.19% | **不成立** |
| H38 | SB vs O0 | ≤ +1% | — | — | — | 揃ってから |
| H42 | SBF vs O0 | ≤ +1% | — | — | — | 揃ってから |

<!-- results:end -->
