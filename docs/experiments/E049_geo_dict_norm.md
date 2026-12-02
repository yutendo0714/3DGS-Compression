# E049：潰れない幾何の辞書 — 問い合わせを、シーンのanchorにわたって中心化・規格化し、cosineで項目を選ぶ（GDN、2 seed）

- 作成：2026-11-27 16:12（目的・仮説・判定基準は結果を見る前に固定） / 状態：完了（2026-12-02、H49・H49-Dとも不成立）
- 位置付け：
  - [RESEARCH_PLAN.md](../RESEARCH_PLAN.md) §7の候補7。新テーマの軸（外部の辞書を、どのシーンでも意味が同じ量で問い合わせる）の、[E047](E047_geo_context.md)のGDを直した形。
  - E047のGD（復号済みのanchorの並びの記述子 → 共有の幾何の符号器E → 辞書のブロック）では、学ぶ段（GD6、30,000回）の6シーンでも、開発用のrunでも、すべてのanchorの注意が同じ1つの項目（42番）に集まった。辞書は、どのanchorにも同じベクトルを足すだけで、情報を足さない。
  - 原因の読み（[`gsclab.probes.geo_spread`](../../src/gsclab/probes/geo_spread.py)で測った）：
    - 幾何の埋め込みe = E(記述子)は、最後がGELUなので、ほぼ正の値をとる。anchorに共通の成分（anchorにわたる平均）が、ばらつきより大きい（GD6の開発用のrunで、平均のノルム20.7に対して標準偏差のノルム13.7。E047の試運転の600回でも13.7と4.3）。
    - 問い合わせq = e W_Qを正規化していないので、共通の成分に向いた1つの項目が、どのanchorでも勝つ。GD6のlogitの1位と2位の差は平均30.7で、softmaxは実質1つの項目しか選ばない。
    - E047の試運転（600回）では、まだ潰れていなかった（logitの差は0.01〜0.02で、ほぼ一様）。潰れたのは、学ぶ段の途中である。
  - この実験は、問い合わせを、シーンのanchorにわたって中心化・規格化し、項目との近さをcosineで測る。共通の成分では、どの項目も勝てない。VQのコードブックの崩壊への定番の対策（入力の正規化、cosineでの照合）にならう。
- 開発用のシーン：counter・kitchen・bonsai（§7）。2 seed（0・1、§6）。

## 方法

### モデル（[`gsclab.models.cosa_orbit_geo`](../../src/gsclab/models/cosa_orbit_geo.py)に、既定で切れたフラグ`model.geo_dict_norm`を足す）

- E047のGDと同じ（Orbit-T、記述子5個 × 5スケール、幾何の符号器の幅32、辞書128 × 32、FFNの幅64、シーンごとの写像Pは0から始まる）。違いは、辞書の注意のlogitだけ：
  - E047：logit = (e W_Q)(D W_K)ᵀ / τ。
  - この実験：ê = (e − μ) / (σ + 10⁻⁶)（μ・σは、そのシーンの今のanchorの集合にわたる、次元ごとの平均と標準偏差）、logit = s · cos(ê W_Q, D W_K)。s = exp(log s)は学ぶ大きさで、√dから始め、32を超えない。
  - 値の側（e′ = e + FFN(A D)）は変えない。μ・σは復号済みのanchorから決まるので、復号器も同じ値を作る。
- `geo_dict_norm=false`（既定）では、E047のモデルのまま、1ビットも変わらない（テストで確かめる）。

### 共有の部品を学ぶ（[`gsclab.models.cosa_geo_pretrain`](../../src/gsclab/models/cosa_geo_pretrain.py)、GDN6）

- E047のGD6と同じ（E041のDL3DVの6シーンと、その公式のScaffold-GS 15K、同じλの割り当て、30,000回、seed 0）。違いは`model.geo_dict_norm=true`だけ。

### 系

| 系 | 中身 | run |
|---|---|---|
| O3 | Orbit-T（シーンごとの確率モデルを送る） | E023（seed 0）、[E039](E039_o3_seed_reference.md)（seed 1） |
| GM | O3＋DL3DVで学んだ幾何の符号器（固定、送らない）＋シーンごとのP（辞書なし） | E047 |
| GD | GMに辞書を足したもの（潰れた） | E047 |
| **GDN** | GDの辞書の問い合わせを、中心化・規格化とcosineにしたもの。GDN6を固定して送らない | **新規**：学ぶ段1回 ＋ 3シーン × 3レート × seed 0・1 = 18 run |

- 送る量は、GD・GMと同じ（シーンごとのPを含む確率モデル40,592 B。共有の幾何のブロックは送らない）。

## 判定基準（事前固定）

- 指標は、E047と同じ：実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS。3シーンの平均曲線どうしのBD-rate（PCHIP、共通区間）。2 seedの平均曲線で判定する（§6）。
- **H49**（主）：GDN vs O3で、PSNRのBD-rate ≤ −1%、かつSSIM・LPIPSのBD-rate ≤ 0（H47と同じ幅）。
- **H49-D**（辞書の効き目）：GDN vs GMで、PSNRのBD-rate ≤ −0.5%、かつSSIM・LPIPSのBD-rate ≤ 0（H47-Dと同じ幅）。
- 判定は、GDNの18 runと、GMの18 run（E047）が揃った時点で行う。外れ値は除外しない。

判定：

- H49が成立 →「どのシーンでも意味が同じ量（復号済みの幾何）で問い合わせる外部の辞書は、O3を超えた」と記録する。最終の評価（10シーン）と、学ぶシーンを増やした版を設計する。
- H49が不成立で、H49-Dが成立 → 辞書は効くが、全体ではO3に届かないと記録する。E048のAD（シーンに合わせる確率モデル）と組み合わせる形を次に設計する。
- 両方が不成立 → 記述の数字（辞書の使われ方、streamごとのバイト、latentのチャネル）で、どこで効かなかったかを分ける。辞書がまだ潰れているなら（GDN6の6シーンで実質の項目が2以下）、使われ方への正則化（使われ方のentropyに罰をかける）や、使われない項目の入れ替えを、次に設計する。

記述（判定に使わない）：

- GDN6の学ぶ段の6シーンと、GDNの開発用のrunの辞書の使われ方（[`dict_usage`](../../src/gsclab/probes/dict_usage.py)：実質の項目、上位の割合、項の大きさ。[`geo_spread`](../../src/gsclab/probes/geo_spread.py)：logitの差、いちばん選ばれる項目の割合）。同じ点の2つのseedの重なり、シーンをまたいだ重なり。
- GDN vs GD（潰れた辞書と、直した辞書）。seedごと・シーンごとのBD-rate、streamごとのバイト、latentのチャネル。

## 実行

- 試運転（判定に使わない）：E047の試運転と同じ形（DL3DVの2シーン・解像度1/4・600回の学ぶ段 → counterの解像度1/4のGDN）。台帳と`decode_check`。600回では潰れ方は分からない（E047の試運転では、まだ潰れていなかった）ので、辞書の使われ方は判定にも試運転の合否にも使わない。
- キュー：tmux `e049`、`scripts/train/queue_E049.sh`：試運転 → GDN6の学ぶ段（7.0 GB、落ちたら9.0 GB）→ 学ぶ段の6シーンの台帳と`decode_check`と辞書の使われ方 → GDNの18 run（λ0.002、0.008、0.0006の順、各3シーン、seed 0の後にseed 1。予約はGDと同じ：7.8・9.0・9.6 GB、落ちたら1.5 GB足す）。
- GPUの順番（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)）：E048のpart bの後、E042の前。

## 経過

- 2026-11-27 16:12、事前登録した。
- 16:17、モデルのフラグ（`model.geo_dict_norm`、[`cosa_orbit_geo`](../../src/gsclab/models/cosa_orbit_geo.py)の`geo_dict_logits`）、表（[`gsclab.analysis.geo_dict_norm`](../../src/gsclab/analysis/geo_dict_norm.py)）、試運転（[`trial_E049.sh`](../../scripts/train/trial_E049.sh)）、キュー（[`queue_E049.sh`](../../scripts/train/queue_E049.sh)）を用意した。
  - テスト（`test_orbit_geo_norm_query_ignores_a_shared_component_and_the_decoder_follows`）：フラグが切れていれば、logitはE047の式と演算ごとに同じであること（E047のrunは、このモジュールで回っている）。フラグを入れると、anchorに共通の成分と次元ごとの大きさを変えてもlogitが変わらないこと、大きさが√dから始まり32を超えないこと、復号器が同じ平均と広がりで復号できること、を確かめる。geo系のテストは5つとも通った。
  - GPUの順番は、E048のpart bの後、E042の前（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)）。試運転は、キューを入れる前に、短いprobeとして手で回す（6 GB）。
- 16:31〜16:41、試運転を手で回し、通った（判定に使わない。tmux `e049t`、logは`logs/e049t.log`）。
  - 最大のGPUメモリ：学ぶ段（2シーン、1/4解像度、600回）は0.81 GiB確保、counterのGDNは3.88 GiB確保（4.57 GiB予約）。上限は6 GB。
  - 学ぶ段の2シーンとcounterのGDNで、台帳と`decode_check`が通った。送る確率モデルは40,592 B（GDと同じ）。`decode_check`はCPUで復号するので、GPUで符号化したときと同じ平均と広がりを、復号器も作れていることになる。
- 16:41、キューを入れた（tmux `e049`）。GPUの順番（E048のpart bの後）を待つ。
- 11-29 16:27、GPUの順番を、E047のpart b（Gのrun）の後、E046・E048の前に移した（[`configs/gpu_order.txt`](../../configs/gpu_order.txt)）。判定基準は変えていない。
  - 理由：[E047](E047_geo_context.md)のH47が2 seedで成立し、得は共有の幾何の符号器から来た（GDの辞書は1項目に潰れていた）。潰れない辞書が、その符号器にさらに足すかを確かめるこの実験が、テーマの軸で最も直接の問いになった。
  - 学ぶ段（7.0 GB）は、E046の18シーン目のScaffold-GSが終わった後の空きで始まる見込み。
- 11-29 16:42、WSLを立ち上げ直した後の入れ直しで、GDN6の学ぶ段を始めた（7.0 GB。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1eseszid)）。18:51に30,000回のうち6,500回（7,206秒。4,000回から後は約0.93回/秒）。このままなら、11-30 02:00ごろに終わる見込み。
- 11-29 19:1x、[E051](E051_pretrain_seed.md)を事前登録した（E047の学ぶ段を、seed 1でもう一度回す）。H49-D（GDN vs GM）は、学ぶ段1回どうしの比べなので、E051で測る学ぶ段どうしの差と並べて読む。この実験の判定基準は変えない。
- 12-01 00:46、11-30 01:26〜23:54を記録した（この間、この作業のセッションが切れていて、記録していなかった。キューは止まらずに動いた。記述。判定は18本が揃ってから）。
  - GDN6の学ぶ段は、11-30 01:26に30,000回を終えた（8.73時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1eseszid)）。6シーンの台帳・`decode_check`・辞書の使われ方を確かめ、01:39に終わった。
  - **辞書は潰れなかった**：
    - 6シーンで、実質の項目は41.4〜74.2（128のうち）、最上位の項目の割合0.05〜0.11、項のRMS比1.44〜1.61。anchorごとの実質の項目は5.4〜6.2。
    - E047のGD6は、6シーンとも実質1.0、最上位の割合1.00だった。
    - 開発用のGDNの8本でも、実質の項目32.4〜74.3、最上位の割合0.07〜0.19。
  - seed 0の8本（終わった時刻、W&B）：
    - λ0.002：counter（03:55、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8a4b60gf)）、kitchen（07:06、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/t36cu31f)）、bonsai（10:17、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ww9tiabt)）。
    - λ0.008：counter（12:44、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/39wzdfq4)）、kitchen（15:43、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/a6df2i8o)）、bonsai（18:32、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qv6vc6rz)）。
    - λ0.0006：counter（21:02、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1dxso77e)）、kitchen（23:54、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q50hw9n1)）。
    - どれも、台帳と`decode_check`が通った。23:57に、bonsai λ0.0006 seed 0を始めた。
  - 同じseed 0どうしの、同じサイズでの差（8点）：
    - GDN vs GM：平均−0.022 dB（SE 0.036）。counter λ0.002だけが−0.253で、残りの7点は−0.032〜+0.099（平均+0.011）。
    - GDN vs GD：平均−0.033。GDN vs O3：平均+0.078（O3の崩れた点、counter λ0.008の+0.568を含む）。
  - counter λ0.002 seed 0のGDNでは、最後の剪定の後に量子化のスケールが落ちた（[`late_training`](../../src/gsclab/analysis/late_training.py)のlogの落ちの合計−0.37。25,000→30,000回でPSNR −0.18 dB）。同じ点で、E047のGも崩れた（−0.42、−1.66 dB）。GMとO3は落ちていない（−0.03・−0.02。+0.07・+0.06 dB）。
- 12-01 03:22、seed 0の9本目を記録した（記述。判定は18本が揃ってから）。
  - bonsai λ0.0006 seed 0は03:13に終わった（学習3.23時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/kjo3009v)）。32.955 dB / 4.884 MB。台帳と`decode_check`が通った。辞書：実質の項目54.1、最上位の割合0.12、項のRMS比1.43。
  - これでGDNのseed 0の9本が揃った。9本の辞書：実質の項目32.4〜74.3（128のうち）、最上位の割合0.07〜0.19。
  - この点の、同じサイズでの差（seed 0）：
    - vs GM +0.007、vs GD −0.042、vs O3 −0.062、vs G −0.109。
    - 最後の剪定の後の量子化のスケールの落ち（[`late_training`](../../src/gsclab/analysis/late_training.py)）は−0.03（25,000→30,000回でPSNR +0.19 dB）。同じ点のGMは−0.22（+0.12 dB）、GDは−0.05（+0.19）、Gは−0.03（+0.22）、O3は−0.07（+0.25）。
  - seed 0の9点（記述。判定は2 seedの平均曲線）：
    - GDN vs GM：同じサイズでの差の平均−0.019 dB（SE 0.032、正は9点のうち5点、1点を抜いた平均の最小−0.033）。counter λ0.002（−0.253）を除く8点の平均は+0.011。BD-rate +3.28% / +5.76% / +5.18%（PSNR / SSIM / LPIPS）。BD-PSNR −0.033 dB。
    - GDN vs O3：+0.062（SE 0.071。O3の崩れた点、counter λ0.008の+0.568を含む）。BD-rate +2.11% / +1.70% / +1.54%。BD-PSNR +0.011 dB。
      - BD-rateとBD-PSNRで符号が逆なのは、平均する区間が違うため。BD-rateは2つの曲線に共通のPSNRの区間で、BD-PSNRは共通のサイズの区間で平均する。
      - GDNは低いレート（λ0.008）で3シーンとも得をし（+0.11〜+0.57）、中・高いレートでは損が多い。
      - 3シーンの平均曲線で、GDNの最も低い点（29.458 dB / 1.005 MB）は、O3の最も低い点（29.183 dB / 1.007 MB）よりPSNRが高い。そのため、GDNが得をする低いレートの端（29.18〜29.46 dB）は、BD-rateの区間からは外れ、BD-PSNRの区間には入る。
    - GDN vs GD：−0.034（SE 0.030）。BD-rate +7.04%、BD-PSNR −0.067 dB。
  - 03:15:56に、seed 1の1本目（counter λ0.002）を始めた（W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/udtyxu1n)）。seed 1は残り9本。
  - 03:14:41〜03:15:55、run間のprobe（1.5 GB）の間、e049の予約の残り（9.6 − 1.5 = 8.1 GB）が数えられ、E052は待った。12-01に直したgpuroom（[E052](E052_end_of_training.md)の経過）の通り。11-30には、ここでE052が入っていた。
- 12-01 06:08、seed 1の1本目、counter λ0.002 seed 1が終わった（学習2.85時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/udtyxu1n)。台帳と`decode_check`が通った。記述）。
  - 29.512 dB / 3.077 MB。辞書：実質の項目72.3、最上位の割合0.07、項のRMS比1.46（同じ点のseed 0は72.2・0.07・1.46）。
  - 同じseed 1どうしの、同じサイズでの差：O3より+0.029 dB、GMより+0.031 dB、GDより+0.003 dB。Gとは、PSNR +0.012 dB、サイズ +0.06%（Gのseed 1のcounterの曲線が揃っていないので、サイズは換算していない）。
  - 最後の剪定の後の量子化のスケールの落ちは−0.06（25,000→30,000回でPSNR +0.11 dB）。seed 0のこの点で起きた落ち（−0.37、−0.18 dB）は、seed 1では起きなかった。Gも同じで、seed 0は−0.42（−1.66 dB）、seed 1は−0.04（+0.08 dB）。
  - 06:11に、kitchen λ0.002 seed 1を始めた（W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2dr15vri)）。seed 1は、走っている1本を含めて残り8本。run間のprobeの間、E052は待った。
- 12-01 09:27、kitchen λ0.002 seed 1が終わった（学習3.24時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/2dr15vri)。台帳と`decode_check`が通った。記述）。
  - 31.054 dB / 2.958 MB。辞書：実質の項目34.4、最上位の割合0.13、項のRMS比1.42。
  - 同じseed 1どうしの、同じサイズでの差：O3より+0.024 dB、GMより−0.015 dB、GDより−0.001 dB。Gとは、PSNR −0.048 dB、サイズ +0.86%。量子化のスケールの落ちは−0.08（+0.07 dB）。
  - seed 1の2点の平均：GMより+0.008 dB、O3より+0.026 dB。
  - 09:29に、bonsai λ0.002 seed 1を始めた（W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mqjqjo8r)）。seed 1は、走っている1本を含めて残り7本。入れ替わりの間、E052は待った。
- 12-01 13:03、bonsai λ0.002 seed 1が終わった（学習3.52時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mqjqjo8r)。台帳と`decode_check`が通った。記述）。
  - 32.249 dB / 2.520 MB。辞書：実質の項目57.3、最上位の割合0.09、項のRMS比1.50（同じ点のseed 0と同じ）。
  - 同じseed 1どうしの、同じサイズでの差：O3より−0.058 dB、GMより−0.046 dB、GDより−0.105 dB。Gとは、PSNR −0.088 dB、サイズ +0.44%。量子化のスケールの落ちは−0.06（+0.29 dB）。
  - seed 1の3点（λ0.002の3シーン）の平均：GMより−0.010 dB、O3より−0.002 dB、GDより−0.034 dB。
  - 13:05に、counter λ0.008 seed 1を始めた（W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/e44op1oq)）。seed 1は、走っている1本を含めて残り6本。入れ替わりの間、E052は待った。
- 12-01 23:58、14:11〜23:55を記録した（この間、この作業のセッションが切れていて、記録していなかった。キューは止まらずに動いた。記述。判定は18本が揃ってから）。
  - seed 1の5本（終わった時刻、W&B）。どれも、台帳と`decode_check`が通った。同じseed 1どうしの、同じサイズでの差は、O3・GM・GDの順。
    - counter λ0.008（15:39、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/e44op1oq)）：28.336 dB / 1.089 MB。−0.039・−0.044・−0.022 dB。辞書：実質の項目74.2、最上位の割合0.07。
    - kitchen λ0.008（18:12、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/yxo3aqec)）：29.454 dB / 0.966 MB。+0.023・+0.012・−0.010 dB。辞書：32.6・0.19。
    - bonsai λ0.008（20:22、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/r42crpqj)）：30.501 dB / 0.962 MB。−0.045・−0.004・−0.032 dB。辞書：49.3・0.11。
    - counter λ0.0006（21:54、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/dwrpg2g8)）：29.885 dB / 5.564 MB。+0.028・−0.046・+0.028 dB。辞書：66.5・0.07。
    - kitchen λ0.0006（23:50、[run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/7cobcts0)）：31.621 dB / 5.977 MB。−0.023・−0.021・+0.000 dB。辞書：36.4・0.10。
  - どの点の辞書の使われ方も、seed 0の同じ点とほぼ同じ（実質の項目の差は2以内）。量子化のスケールの落ちは−0.03〜−0.15で、崩れた点はない。
  - 17:28にE047のGのキューが終わってから、学習が速くなった（counter λ0.0006 seed 1は1.45時間。seed 0は2.4〜3.5時間）。
  - seed 1の8点の、同じサイズでの差の平均：GMより−0.016 dB、O3より−0.008 dB、GDより−0.017 dB、Gより−0.008 dB。
  - 2 seedの17点で、GDN vs GMは−0.018 ± 0.017 dB（17点のうち7点が正）。辞書が使われても、辞書なしのGMとの差はゼロに近い。
  - 23:53に、最後の1本、bonsai λ0.0006 seed 1を始めた（W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8br70n3x)）。
- 12-02 02:18、最後の1本、bonsai λ0.0006 seed 1が02:14に終わった（学習2.25時間。W&B [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8br70n3x)。台帳と`decode_check`が通った。記述）。
  - 33.007 dB / 4.876 MB。辞書：実質の項目53.8。同じseed 1どうしの、同じサイズでの差：O3より−0.028 dB、GMより+0.013 dB、GDより−0.018 dB、Gより+0.008 dB。量子化のスケールの落ちは−0.08（+0.31 dB）。
  - これでGDNの18本が揃った。キューは02:16:50に終わった（exit 0）。

## 結論（H49・H49-D、2026-12-02 02:18）

- **H49：不成立**（事前の規則のまま）。GDN vs O3の2 seedの平均曲線で、PSNRのBD-rate +1.08%、SSIM +0.42%、LPIPS +0.12%（基準：PSNR ≤ −1%、SSIM・LPIPS ≤ 0）。
  - seed 0は+2.11%・+1.70%・+1.54%、seed 1は+0.40%・−1.06%・−1.35%。
  - BD-PSNR +0.002 dB。18点の対応のある比べ+0.026 ± 0.036 dB（18点のうち8点が正、1点を抜いた平均の最小−0.006）。
- **H49-D：不成立**（事前の規則のまま）。GDN vs GMの2 seedの平均曲線で、PSNR +2.02%、SSIM +3.20%、LPIPS +2.87%（基準：PSNR ≤ −0.5%、SSIM・LPIPS ≤ 0）。
  - seed 0は+3.28%・+5.76%・+5.18%、seed 1は+0.70%・+0.49%・+0.42%。
  - BD-PSNR −0.022 dB。18点の対応のある比べ−0.016 ± 0.016 dB（8点が正）。counter λ0.002 seed 0（GDNだけが最後の5,000回で崩れた点）を除くと、−0.002 ± 0.009 dB（17点。判定には使わない）。
  - 事前の取り決めどおり、H49-Dは学ぶ段1回どうしの比べなので、[E051](E051_pretrain_seed.md)で測る学ぶ段どうしの差と並べて読む（E051はまだ回っていない）。
- 事前の分岐：両方が不成立。GDN6の6シーンで実質の項目は41〜74で、辞書は潰れていない。よって「使われ方への正則化・項目の入れ替え」の枝には入らず、記述の数字で、どこで効かなかったかを分ける（下）。
- どこで効かなかったか（記述）：
  1. **辞書は使われている。** 開発用の18本で、実質の項目は32.4〜74.3（128のうち）、最上位の割合は0.07〜0.19。
  2. **どの項目を引くかは、シーンの幾何で決まる。** 項目ごとの平均の重みの重なり（2つの分布の小さい方の和、0〜1）は次のとおり。
     - 同じ点のseed 0とseed 1：0.990（0.968〜0.997）。
     - 同じseed・同じレートのシーンどうし：0.489。
     - 同じシーンのレートどうし：0.812。
     - 辞書は、シーンの形に応じて引き分けられていて、学習の乱数にはほとんど左右されない。
  3. **それでも、どのstreamも減らない。** GDN − GM（18点の平均、GMのファイルに対する%）は、合計+0.09%（特徴 +0.04、latent +0.09、offset −0.06、ほかは±0.02以内）。latentの潰れたチャネル（0〜2個）は、ほかの系と同じ程度である。
  4. **同じサイズでの質は、GMと同じ**（崩れた点を除いて−0.002 ± 0.009 dB）。[E047](E047_geo_context.md)のGDの辞書は1項目に潰れていたが、潰れない辞書（GDN）も、辞書なし（GM）を超えない。
- 読み（判定に使わない）：
  - 辞書を引く問い合わせは、共有の符号器の出力eだけで、eはanchorのまわりの形の記述（25個の数）だけから作られる。辞書の出力（e' = e + FFN(注意(e)·D)）は、eから決まる関数である。
  - つまり、辞書は、形の記述が持つ以上の情報を足せない。足すのは表現の幅だけで、その幅は、符号器とシーンごとの写像Pで、すでに足りている（シーンごとに学ぶGも、GM・GDと±0.01 dBで同じだった）。
  - DCAEの辞書が効くのは、問い合わせ（ハイパープライアと復号済みのスライス）が、符号化する中身そのものの情報を持つからだと考えられる。ここでの問い合わせは、中身ではなく、すでに両側が持つ幾何だけである。
  - 次に辞書を試すなら、問い合わせに、形以外の情報を入れる必要がある。たとえば、anchorの復号済みのlatent、同じanchorで先に復号したstream、近傍の復号済みの属性（[E034](E034_context_headroom.md)のV2〜V4）。ただし、それらはシーンごとの空間にあるので、どのシーンでも意味が同じ形にする写像が、また要る。設計は、[E052](E052_end_of_training.md)の判定（学習の終わり方を全系で変えるか）を見てから行う。
- 研究ログ：[2026-12-02_gdn_verdict](../research_log/2026-12-02_gdn_verdict.md)。

## 結果

（揃ってから）

<!-- results:start -->
### 集計（`python -m gsclab.analysis.geo_dict_norm` が自動生成。開発用の3シーン × 3レート × 2 seed）

BD-rate（runの数：GDN seed 0：9/9、GDN seed 1：9/9、GM seed 0：9/9、GM seed 1：9/9、GD seed 0：9/9、GD seed 1：9/9、O3 seed 0：9/9、O3 seed 1：9/9）：

| 比較 | seed 0：PSNR / SSIM / LPIPS | seed 1 | 2 seedの平均曲線 | 判定 |
|---|---|---|---|---|
| H49：GDN vs O3（PSNR BD ≤ -1%、SSIM・LPIPS ≤ 0） | +2.11% / +1.70% / +1.54% | +0.40% / -1.06% / -1.35% | +1.08% / +0.42% / +0.12% | **不成立** |
| H49-D：GDN vs GM（PSNR BD ≤ -0.5%、SSIM・LPIPS ≤ 0） | +3.28% / +5.76% / +5.18% | +0.70% / +0.49% / +0.42% | +2.02% / +3.20% / +2.87% | **不成立** |
| 記述：GDN vs GD | +7.04% / +6.89% / +5.80% | +2.95% / +0.64% / +0.56% | +5.03% / +3.84% / +3.25% |  |
| 記述：GM vs O3 | -1.07% / -3.80% / -3.42% | -0.31% / -1.56% / -1.78% | -0.89% / -2.67% / -2.66% |  |

共有の部品を学ぶ段（DL3DVの6シーン。各シーンは、共有の部品を送らずに符号化した。記述）：

| 学習 | シーン | λ | PSNR / SSIM / LPIPS | MB | 辞書：実質の項目 / 最上位の割合 / 項のRMS比 |
|---|---|---|---|---|---|
| GD6（E047） | 074b6597 | 0.0006 | 37.627 / 0.9780 / 0.0802 | 2.035 | 1.0 / 1.00 / 1.02 |
| GD6（E047） | 43975fac | 0.002 | 31.943 / 0.8892 / 0.1817 | 1.487 | 1.0 / 1.00 / 0.88 |
| GD6（E047） | 6fbb0354 | 0.008 | 30.834 / 0.8891 / 0.1788 | 1.026 | 1.0 / 1.00 / 1.04 |
| GD6（E047） | 9689fea8 | 0.0006 | 31.554 / 0.9492 / 0.1645 | 2.115 | 1.0 / 1.00 / 0.98 |
| GD6（E047） | a9b62a77 | 0.002 | 30.632 / 0.9386 / 0.1121 | 3.049 | 1.0 / 1.00 / 1.01 |
| GD6（E047） | bc292846 | 0.008 | 31.395 / 0.9297 / 0.1867 | 0.755 | 1.0 / 1.00 / 0.97 |
| GDN6 | 074b6597 | 0.0006 | 37.631 / 0.9779 / 0.0803 | 2.040 | 74.2 / 0.05 / 1.44 |
| GDN6 | 43975fac | 0.002 | 31.891 / 0.8886 / 0.1824 | 1.489 | 41.4 / 0.11 / 1.45 |
| GDN6 | 6fbb0354 | 0.008 | 30.823 / 0.8896 / 0.1793 | 1.031 | 72.7 / 0.05 / 1.61 |
| GDN6 | 9689fea8 | 0.0006 | 31.617 / 0.9491 / 0.1648 | 2.123 | 71.6 / 0.06 / 1.46 |
| GDN6 | a9b62a77 | 0.002 | 30.651 / 0.9386 / 0.1124 | 3.043 | 56.1 / 0.10 / 1.51 |
| GDN6 | bc292846 | 0.008 | 31.553 / 0.9300 / 0.1869 | 0.748 | 69.7 / 0.06 / 1.49 |

同じ点の比べ（seed 0）：

| シーン | λ | O3：PSNR / MB | GM | GD | GDN | サイズ GDN/GM − 1 | ΔPSNR GDN − GM | GDNの辞書：実質の項目 / 最上位の割合 / 項のRMS比 |
|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 29.834 / 5.580 | 29.857 / 5.561 | 29.859 / 5.584 | 29.862 / 5.569 | +0.15% | +0.005 | 66.5 / 0.07 / 1.48 |
| counter | 0.002 | 29.412 / 3.110 | 29.463 / 3.089 | 29.471 / 3.086 | 29.211 / 3.094 | +0.16% | -0.252 | 72.2 / 0.07 / 1.46 |
| counter | 0.008 | 27.766 / 1.092 | 28.344 / 1.085 | 28.319 / 1.090 | 28.330 / 1.088 | +0.33% | -0.014 | 74.3 / 0.07 / 1.48 |
| kitchen | 0.0006 | 31.788 / 5.985 | 31.765 / 5.963 | 31.761 / 5.974 | 31.760 / 5.980 | +0.30% | -0.005 | 36.3 / 0.10 / 1.41 |
| kitchen | 0.002 | 31.180 / 2.955 | 31.151 / 2.967 | 31.159 / 2.952 | 31.177 / 2.957 | -0.34% | +0.026 | 34.4 / 0.13 / 1.42 |
| kitchen | 0.008 | 29.370 / 0.978 | 29.497 / 0.964 | 29.455 / 0.963 | 29.498 / 0.964 | -0.03% | +0.001 | 32.4 / 0.19 / 1.45 |
| bonsai | 0.0006 | 33.015 / 4.875 | 32.941 / 4.852 | 32.994 / 4.864 | 32.955 / 4.884 | +0.66% | +0.014 | 54.1 / 0.12 / 1.43 |
| bonsai | 0.002 | 32.349 / 2.509 | 32.240 / 2.515 | 32.373 / 2.510 | 32.341 / 2.518 | +0.11% | +0.101 | 57.3 / 0.09 / 1.50 |
| bonsai | 0.008 | 30.413 / 0.950 | 30.580 / 0.962 | 30.599 / 0.967 | 30.547 / 0.962 | -0.04% | -0.032 | 51.0 / 0.11 / 1.38 |

同じ点の比べ（seed 1）：

| シーン | λ | O3：PSNR / MB | GM | GD | GDN | サイズ GDN/GM − 1 | ΔPSNR GDN − GM | GDNの辞書：実質の項目 / 最上位の割合 / 項のRMS比 |
|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 29.859 / 5.577 | 29.930 / 5.558 | 29.856 / 5.559 | 29.885 / 5.564 | +0.11% | -0.045 | 66.5 / 0.07 / 1.48 |
| counter | 0.002 | 29.484 / 3.081 | 29.483 / 3.086 | 29.508 / 3.075 | 29.512 / 3.077 | -0.29% | +0.028 | 72.3 / 0.07 / 1.46 |
| counter | 0.008 | 28.362 / 1.076 | 28.377 / 1.086 | 28.354 / 1.086 | 28.336 / 1.089 | +0.27% | -0.041 | 74.2 / 0.07 / 1.48 |
| kitchen | 0.0006 | 31.647 / 5.993 | 31.643 / 5.987 | 31.624 / 5.997 | 31.621 / 5.977 | -0.17% | -0.022 | 36.4 / 0.10 / 1.41 |
| kitchen | 0.002 | 31.029 / 2.955 | 31.065 / 2.947 | 31.049 / 2.942 | 31.054 / 2.958 | +0.37% | -0.010 | 34.4 / 0.13 / 1.42 |
| kitchen | 0.008 | 29.420 / 0.958 | 29.437 / 0.963 | 29.462 / 0.965 | 29.454 / 0.966 | +0.30% | +0.017 | 32.6 / 0.19 / 1.45 |
| bonsai | 0.0006 | 33.034 / 4.873 | 33.002 / 4.909 | 33.030 / 4.896 | 33.007 / 4.876 | -0.68% | +0.006 | 53.8 / 0.12 / 1.43 |
| bonsai | 0.002 | 32.303 / 2.512 | 32.288 / 2.508 | 32.349 / 2.511 | 32.249 / 2.520 | +0.49% | -0.039 | 57.3 / 0.09 / 1.50 |
| bonsai | 0.008 | 30.539 / 0.958 | 30.507 / 0.962 | 30.538 / 0.964 | 30.501 / 0.962 | -0.08% | -0.005 | 49.3 / 0.11 / 1.37 |

<!-- results:end -->
