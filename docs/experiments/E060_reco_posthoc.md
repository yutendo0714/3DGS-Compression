# E060：ReCo-P — 学習の後に符号器が合わせる、anchorごとの量子化のステップ（学習しない。O3の開発用の18本、E059と同じ）

- 作成：2026-12-07 02:54（目的・仮説・判定基準は結果を見る前に固定） / 状態：完了（H60成立、12-07 03:36）
- 位置付け：
  - ReCo（3案の1つ）のステップの方向の、次の形である。
  - [E032](E032_reco_regions.md)（ReCo-S2。学習で領域コードを学ぶ形、11-22に事前登録）は、21本のうち2本で止めたままである。対象の7シーンのうち4つを最終の評価にとっておくと決めたので、このままでは回せない（[計画](../RESEARCH_PLAN.md)の12-06 04:01の追記）。
  - 開発用の3シーンで作り直す前に、[E029](E029_reco_heldout.md)の結果ファイル（E023のO3、seed 0、30,000回）を、同じビットでのPSNRの差（dB）で読み直した（12-07 02:45、GPUなし）。
    - 復号器が実現できる形の余地は、予測の形（pred(0.5)）で平均+0.020 dB（9本すべて正、+0.008〜+0.042 dB）。領域の形は、runごとに最良のBを選んで+0.023 dBだった。
    - 真の感度を使う理想（w(0.5)）は、+0.053 dBである。
    - 学習を変える比べでは、Aの段の後の18点で分けられる大きさが約0.03 dBである（[E053](E053_anneal_all_arms.md)）。学習で取る形（E022・E032）は、余地をすべて取っても見える差になりにくい。
    - 学習しない形なら、同じ学習済みのモデルの上での比べになり、学習の揺れが入らない（[E056](E056_mask_head.md)・[E057](E057_geom_context.md)・[E059](E059_snapped_anchors.md)と同じ）。E029の予測の形は、9本すべてで正だった。
  - そこで、E029の予測の形を、実際の容器で符号化する方法にする（ReCo-P）。
    - 符号器は、学習の後に、訓練視点の感度から予測器を合わせて送る。
    - 復号器は、属性の前に持つ量から、同じステップを導く。

## 方法

### 符号化（[`gsclab.models.cosa_reco_posthoc`](../../src/gsclab/models/cosa_reco_posthoc.py)）

- anchor iのstream k（offset・Gaussのスケール・特徴）の対数のステップの倍率：ℓ_ik = clamp(W_k [x, x²] + b_k, ±2) + β。
  - ReCo-Sと同じく、ステップを1/(s e^ℓ)にし、確率モデルのスケールのindexをℓ/Δずらす（[`cosa_reco_steps.StepCoder`](../../src/gsclab/models/cosa_reco_steps.py)）。
- xは、復号器がoffsetより先に持つ量を標準化したものである：融合した文脈c（24 ch）、復号した位置のスケール（対数）、activeなoffsetの数。
  - COSAの復号の順は、幾何 → anchor latent → 文脈 → 位置のスケール → mask → offset → Gaussのスケール → 特徴である。
  - 位置のスケールは、両側で、offsetの確率モデルが読むのと同じテンソルを使う（`predict_offset_and_log_gaussian_scaling`の入力）。
- headの数（標準化の平均と幅、W、b、β：212個）は、ほかのネットワークと同じくfp16で送る（424 B）。
  - COSAの`compress()`は、符号化の前にネットワークをfp16に丸める。そのため、符号器と復号器は同じ値を使う。
  - 復号器はこのクラスである（復号器の変更）。
- headがすべて0なら、属性のstreamはO3と1ビットも違わない（テストで確かめた）。

### 合わせ方（[`gsclab.reco_recode`](../../src/gsclab/reco_recode.py)。符号器の側で、学習しない）

1. 学習済みの状態（`checkpoints/final.pt`）を、Orbitのゲージを畳み、ネットワークをfp16に丸めた形で読む（`compress()`と同じ）。
2. 訓練視点（4枚に1枚）の描画のGauss–Newtonの対角を、学習済みの点で求める（E024〜E029と同じ。Rademacherの射影2回）。anchorの感度w_ikは、そのanchorの符号化する要素の平均である。
3. streamごとに、ln w（w > 0のanchor）を[x, x², 1]にridge回帰で合わせる（E029と同じ罰則、1e-2 × 行数）。
   - 予測ŷから、ℓ = clamp(α/2 · (ŷ − m), ±2) + βとする。α = 0.5、mはŷの、要素の数で重みをつけた平均である。
4. βは3つのstreamに共通である。3つのstreamの符号器のビットが、学習済みの点（ℓ = 0）を超えない最大の値を、二分法で解く。headをfp16に丸めた後に解く。

- 事前に決めた値（調整しない）：
  - α = 0.5：E029で、開発用の3シーンの多くで最良だった。
  - R = 2：ReCo-S、E024〜E029と同じ。
  - 罰則1e-2：E029と同じ。
  - 入力：E029の予測の形と同じ量。
- E029の予測の形との違い：
  - streamごとの水準の合わせ直し（E029の対照「stream」）をしない。学習済みの水準のままにする。
  - 予測器は、全anchorで合わせる（E029は、2つに分けた交差）。

### 測り方（`gsclab.reco_recode`）

- 1本ごとに、ReCo-Pの容器を作り、新しい復号器で復号して、次を確かめる。
  - 幾何・anchor latent・mask・位置のスケールが、元の`scene.bin`をCOSAが復号したものと同じ。
  - 復号器が、符号器と同じ倍率を導く。
  - offset・Gaussのスケール・特徴が、anchorごとのステップの半分以内に戻る。
  - 台帳の成分の合計が、容器のサイズと一致する。
- テスト視点で評価する（COSAの`evaluate_views`：PSNR・SSIM・LPIPS）。
  - 比べる相手は、元の`scene.bin`である。サイズはそのファイル、画質はCOSAの復号を同じ評価にかけたもの。
  - ReCo-Pのサイズは、headを含む。
- 記述（判定に使わない）：
  - 同じビットでのPSNRの差。容器を作らず、量子化し直した属性で測る。headの形（容器の評価と一致するはず）と、理想w(0.5)（真の感度、同じβの規則）。
  - 予測のR²：全anchorと、E029と同じ交差。
  - ℓの広がりと、streamごとのバイトの変化。
- 対象：E059と同じ、O3の開発用の18本（counter・kitchen・bonsai × λ0.0006・0.002・0.008 × seed 0（E023）・seed 1（E039））。
  - 30,000回の学習済みのrunである。学習しないので、Aの段は使わない（E056・E057・E059と同じ）。

## 判定基準（事前固定。E059と同じ形）

- **H60**：ReCo-P vs 元のO3（同じrunの`scene.bin`）で、次をすべて満たす。
  - 18点の同じサイズでの対応のある差（kは、元のO3の、同じシーン・seedの曲線のその点の傾き）が、平均 > 2 SE、かつ、どの1点を除いても平均 > 0。seed 1の9点だけでも、同じ条件を満たす。
  - 3シーン × 2 seedの平均の曲線どうしで、PSNRのBD-rate ≤ −0.5%、SSIM・LPIPSのBD-rate ≤ 0。
  - 全runで、復号の確認が通る。
- 雑音について：学習しないので、比べに学習の揺れは入らない。差は、ステップの割り当てが変わったことだけから来る（決まった値）。
- 予想：同じサイズでPSNR +0.01〜+0.03 dB（E029のseed 0の9本の予測の形は、平均+0.020 dB）、BD-rate約−1〜−3%。SSIM・LPIPSは、感度がL2の誤差のものなので、どちらに動くかは分からない。
- 試運転（下）では、1本（counter λ0.002 seed 0）を全部測る。その数は判定の18本に入る（同じ計算をやり直す）。試運転の結果を見て、基準や方法を変えない。

## その後の分岐（事前に固定）

- 成立 → ReCo-Pを、O3を土台にする系の、学習を変えない符号化の部品に加える。次に：
  - E056・E057・E059と重ねたときに、得が足し合わさるかを記述で測る。E059のoffsetの補正と、offsetのステップは関わる。
  - ReCoの次の形を、別のノートで決める。予測器を豊かにする（小さなMLP、近傍の量）か、ステップに合わせて学習を続ける（Aの段の中で）か。
- 不成立 → どこで失ったかを、記述の数で分けて記録する。
  - 同じビットでのheadの差は正なのに、容器の評価が正でない → 符号化の実装の問題として調べる。
  - 理想w(0.5)の差の平均が+0.01 dB未満 → 「学習済みのO3には、このステップの割り当ての余地がほとんどない」と記録する。
  - 理想は大きいのにheadが小さい → 「復号器が持つ量からは、感度を予測しきれない」と記録する（R²を添える）。
  - PSNRは良いのにSSIM・LPIPSで落ちる → 「L2の感度で決める割り当ては、知覚の指標と取り合う」と記録する。
  - どの場合も、ReCoのステップの方向を続けるかは、別のノートで判断する。

## 実行

- テスト（[`tests/test_gsclab.py`](../../tests/test_gsclab.py)の`reco_posthoc`の3つ）：
  - 当てはめの計算（fp16の標準化、ridge、headの式、βの探索）。
  - headが0なら、容器はO3とheadの424 Bだけ違い、それより後ろのstreamは同じ。
  - 往復で、復号器が符号器と同じ倍率を導き、属性が半ステップ以内に戻り、台帳が合う。
  - 12-07 02:53に3つとも通った（GPUの2つは、`gsclab.capped`で1.4 GBの上限）。
- 試運転：`python -m gsclab.reco_recode --trial outputs/E023/mipnerf360/counter/orbit_lmb0.002_rotsteps_seed0`
  - 実際のrunで、headが0の容器が、元の`scene.bin`とheadの424 Bだけ違い、それより後ろのstreamが同じことを確かめる。
  - 続けて、その1本を測る（W&Bなし、`outputs/E060/_trial`）。
- 本番：tmux `e060p`、[`scripts/analysis/probe_E060.sh`](../../scripts/analysis/probe_E060.sh)。
  - E059と同じ形のprobeである。GPUの予算に4.5 GBの空きがあるのを確かめてから、`gsclab.capped`で上限をつけ、4スレッドで回す。
  - 18本を、seed 1から順に回す。

## 経過（判定に使わない）

- 2026-12-07 02:56、tmux `e060p`で`probe_E060.sh`を入れた。
  - 試運転は、スクリプトの最初に置いた。通ったら`outputs/E060/_trial/passed`を書き、18本を続けて回す。落ちたら止まる。
  - `gsclab.capped`は、モジュールの`main()`の戻り値を終了コードに渡さない。そのため、試運転の失敗は`SystemExit(1)`で止める形にした（ddca694）。
  - GPUの予算に4.5 GBの空きがない（E053の部分bとE058が17.4 GBを予約）ので、空くまで待つ。手で始めるprobeの扱いで、ほかのキューの順番の主張には止められず、予算だけで決まる（E059と同じ）。
- 12-07 03:13、試運転が2回目で通った（03:12:57）。続けて18本の本番が始まった。
  - 1回目（03:08:25）：headが0の容器の確認は通った（3,110,764 B = 元の3,110,340 B + head 424 B、modelの状態より後ろのstreamは同じ、倍率はすべて0）。
    - その後の1本の測定が、最初の評価のLPIPSで、GPUのメモリが足りず止まった（4.48 GBの上限に対し4.34 GB）。
    - 評価の前に、符号器の側の要素ごとのテンソルを消していなかった。参照の復号と評価を先に済ませ、消してから、ReCo-Pの復号器を作る順に直した（725a77c）。
    - headの数は212個（424 B）だった。このノートとdocstringの211個（422 B）は数え間違いで、直した（テストは424 Bで正しかった）。
  - 2回目（03:11:28）：counter λ0.002 seed 0の1本（判定の18本に入る。本番で同じ計算をやり直す）。
    - 元のO3：3,110,340 B、PSNR 29.4123 dB（`results.json`と同じ）、SSIM 0.90197、LPIPS 0.21861。
    - ReCo-P：3,110,771 B（+431 B、+0.014%。headの424 Bを含む）、PSNR 29.4303 dB（+0.0180 dB）、SSIM +0.00023、LPIPS −0.00001。
    - 同じビットでの差（容器を作らない計算）：headの形+0.0180 dB（容器の評価と同じ値）、理想w(0.5) +0.0421 dB。β = −0.041。E029のこのrunの予測の形は+0.0199 dB、理想は+0.0346 dB（どちらも、streamごとの水準を合わせ直した形）。
    - 確認はすべて通った。
      - 符号器と復号器の倍率は、bit単位で同じ。
      - 幾何・anchor latent・mask・位置のスケールは、元の復号と同じ。
      - 属性は、ステップの0.49999以内に戻った。量子化し直した値との差は0。
      - 台帳の成分の合計は、容器のサイズと一致した。
    - GPUのピークは4.30 GB（上限4.48 GB）。anchorの多いrunでは足りなくなるかもしれない。落ちたら、そのrunから上限を上げて回し直す。

- 12-07 03:14〜03:33、本番の18本。
  - 03:13〜03:15の1回目は、1本目（counter λ0.002 seed 1）が通った後、2本目（kitchen λ0.002 seed 1）が参照の評価のLPIPSで、GPUのメモリが足りず止まった（4.48 GBの上限に対し4.35 GB）。
  - 評価を、COSAの`evaluate_views`と同じ演算の2段に分けた（e646d07）。1段目で描画してPSNR・SSIMを測り、8ビットの描画をCPUに残す。2段目で、モデルを消してからLPIPSを測る。確認に使うテンソルもCPUに移した。
  - 03:18に入れ直し、残りの17本が03:33に終わった。GPUのピークは4.24 GB。LPIPSの前のGPUの使用は0.14 GB。

## 結論（2026-12-07 03:36）

- **判定：H60成立**（事前の規則）。18本すべてで、復号の確認が通った。
  - 同じサイズでの差：18点で+0.0186 ± 0.0039 dB（15/18が正、drop-oneの最小 +0.0163）。seed 1の9点で+0.0200 ± 0.0066 dB（drop-oneの最小 +0.0153）。
  - 平均の曲線のBD-rate：PSNR −1.81%、SSIM −0.74%、LPIPS −0.04%。BD-PSNRは+0.0217 dB。
  - サイズの差は+0.007〜+0.045%（headの424 Bと、βを解いたときの端数）で、差はほとんど画質の側に出る。
  - 1本ごとの数とW&Bのrunは、下の自動の表にある。
- ReCo（3案の1つ）のステップの方向で、事前の基準を満たした最初の形である。学習しないので、得は同じ学習済みのモデルの上での決まった値である。
- 記述：
  - 平均の差は、シーンごとにcounter +0.010、kitchen +0.021、bonsai +0.026 dB。λごとに0.0006で+0.018、0.002で+0.025、0.008で+0.014 dB。seed 0は+0.018、seed 1は+0.020 dB。
  - 負の3点は、どれも小さい（counter λ0.008 seed 1 −0.0053、bonsai λ0.008 seed 1 −0.0020、bonsai λ0.002 seed 0 −0.0011 dB）。同じシーン・λでも、seedで大きく違う（bonsai λ0.002：seed 0は−0.0011、seed 1は+0.0580 dB）。
  - 同じビットでの差（容器を作らない計算）は、18本すべてで容器の評価と同じ値だった（食い違いの最大0.0000 dB）。
  - 理想w(0.5)は平均+0.0422 dBで、headはその約45%を取った。
    - 2本では、headが理想を上回った。理想は、訓練視点の感度にα = 0.5の規則を当てたもので、テスト視点での上限ではない。
  - 同じseed 0の9本で、E029の予測の形（streamごとの水準を合わせ直した形）は平均+0.0195 dB、ReCo-Pは+0.0176 dBだった。
  - 予測のR²（交差）の平均は、offset 0.31、Gaussのスケール 0.29、特徴 0.47。ℓの広がり（要素で重みをつけた標準偏差）は、0.21・0.18・0.26。
  - streamごとのバイトの変化の平均は、offset −8.3 KB、Gaussのスケール −4.8 KB、特徴 +13.2 KB。βが共通なので、anchorの間だけでなく、streamの間でもビットが動いた。
  - SSIMは、18本すべてで上がった（平均+0.00017）。LPIPSの差の平均は−0.00008で、BD-rateは0をわずかに下回った（−0.04%）。
- 実装の記録：
  - 評価は、試運転の後に、メモリのため、COSAの`evaluate_views`の演算を2段に分けたものにした。
    - 同じ参照（counter λ0.002 seed 0）で、`evaluate_views`の値（試運転）とbit単位で同じだった。
    - counter λ0.002 seed 1の1本だけは、前の形（`evaluate_views`）で測った。その参照の値は、`results.json`と同じである。
  - 感度の計算（描画の逆伝播の足し合わせ）は、回すたびにわずかに変わる。同じrunの試運転と本番で、ReCo-Pは3 B、PSNR +0.00005 dB違った。判定には効かない大きさである。
- その後の分岐（事前に固定）：ReCo-Pを、O3を土台にする系の、学習を変えない符号化の部品に加える。次に：
  - E056・E057・E059と重ねたときに、得が足し合わさるかを記述で測る（E059のoffsetの補正と、offsetのステップは関わる）。
  - ReCoの次の形を、別のノートで決める。候補は、予測器を豊かにする形（小さなMLP、近傍の量。理想との差は約+0.023 dB）と、ステップに合わせて学習を続ける形（Aの段の中で）である。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.reco_posthoc` が自動生成）

runの数：18/18

| シーン | λ | seed | 元のO3：PSNR / B | ReCo-P：PSNR / B（サイズの差） | PSNRの差 | 同じビットでの差：head / 理想w(0.5) | R²（特徴、交差） | ℓの広がり（offset / Gaussのスケール / 特徴） | 確認 | W&B |
|---|---|---|---|---|---|---|---|---|---|---|
| counter | 0.0006 | 0 | 29.834 / 5,579,654 | 29.836 / 5,580,085（+0.008%） | +0.0023 | +0.0023 / +0.0185 | 0.432 | 0.22 / 0.18 / 0.25 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9hbrbhz6) |
| counter | 0.002 | 0 | 29.412 / 3,110,340 | 29.430 / 3,110,768（+0.014%） | +0.0181 | +0.0181 / +0.0421 | 0.410 | 0.16 / 0.14 / 0.23 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/koesnm07) |
| counter | 0.008 | 0 | 27.766 / 1,091,745 | 27.783 / 1,092,162（+0.038%） | +0.0161 | +0.0161 / +0.0376 | 0.463 | 0.15 / 0.14 / 0.25 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3a1slfrm) |
| kitchen | 0.0006 | 0 | 31.788 / 5,984,952 | 31.803 / 5,985,375（+0.007%） | +0.0152 | +0.0152 / +0.0390 | 0.397 | 0.22 / 0.20 / 0.21 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/r1y2ogh9) |
| kitchen | 0.002 | 0 | 31.180 / 2,954,930 | 31.202 / 2,955,352（+0.014%） | +0.0220 | +0.0220 / +0.0579 | 0.404 | 0.19 / 0.17 / 0.20 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/xf109khb) |
| kitchen | 0.008 | 0 | 29.370 / 978,273 | 29.387 / 978,695（+0.043%） | +0.0171 | +0.0171 / +0.0464 | 0.357 | 0.20 / 0.17 / 0.19 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/y687egon) |
| bonsai | 0.0006 | 0 | 33.015 / 4,874,998 | 33.039 / 4,875,393（+0.008%） | +0.0236 | +0.0236 / +0.0587 | 0.537 | 0.27 / 0.21 / 0.32 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q2v0nz4i) |
| bonsai | 0.002 | 0 | 32.349 / 2,509,076 | 32.348 / 2,509,485（+0.016%） | -0.0011 | -0.0011 / +0.0299 | 0.511 | 0.23 / 0.18 / 0.30 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/0jhka6a9) |
| bonsai | 0.008 | 0 | 30.413 / 950,289 | 30.458 / 950,710（+0.044%） | +0.0449 | +0.0449 / +0.0951 | 0.559 | 0.20 / 0.16 / 0.32 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/socj587z) |
| counter | 0.0006 | 1 | 29.859 / 5,577,109 | 29.872 / 5,577,521（+0.007%） | +0.0137 | +0.0137 / +0.0225 | 0.453 | 0.22 / 0.19 / 0.26 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ujdb1qxf) |
| counter | 0.002 | 1 | 29.484 / 3,081,429 | 29.498 / 3,081,864（+0.014%） | +0.0145 | +0.0145 / +0.0173 | 0.454 | 0.17 / 0.15 / 0.24 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rnx0achq) |
| counter | 0.008 | 1 | 28.362 / 1,076,326 | 28.357 / 1,076,746（+0.039%） | -0.0053 | -0.0053 / +0.0390 | 0.476 | 0.14 / 0.14 / 0.26 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/u5f3a79l) |
| kitchen | 0.0006 | 1 | 31.647 / 5,992,730 | 31.666 / 5,993,159（+0.007%） | +0.0199 | +0.0199 / +0.0523 | 0.409 | 0.22 / 0.21 / 0.22 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/84lgrphs) |
| kitchen | 0.002 | 1 | 31.029 / 2,954,937 | 31.066 / 2,955,343（+0.014%） | +0.0372 | +0.0372 / +0.0277 | 0.443 | 0.19 / 0.18 / 0.21 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ywm37tt5) |
| kitchen | 0.008 | 1 | 29.420 / 958,150 | 29.433 / 958,578（+0.045%） | +0.0137 | +0.0137 / +0.0685 | 0.464 | 0.22 / 0.19 / 0.22 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/648mkvh8) |
| bonsai | 0.0006 | 1 | 33.034 / 4,872,981 | 33.067 / 4,873,376（+0.008%） | +0.0329 | +0.0329 / +0.0360 | 0.599 | 0.29 / 0.23 / 0.34 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/jy1fh1h8) |
| bonsai | 0.002 | 1 | 32.303 / 2,512,366 | 32.361 / 2,512,766（+0.016%） | +0.0580 | +0.0580 / +0.0414 | 0.588 | 0.22 / 0.18 / 0.32 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/qad497te) |
| bonsai | 0.008 | 1 | 30.539 / 957,644 | 30.537 / 958,057（+0.043%） | -0.0020 | -0.0020 / +0.0289 | 0.547 | 0.19 / 0.15 / 0.31 | OK | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1hsyxtg8) |

- **H60：成立**（同じサイズでの差：18点 +0.0186 ± 0.0039 dB（15/18が正、drop-oneの最小 +0.0163）、seed 1の9点 +0.0200 ± 0.0066 dB（drop-oneの最小 +0.0153）。平均の曲線のBD-rate：PSNR -1.81%、SSIM -0.74%、LPIPS -0.04%。BD-PSNR +0.0217 dB。基準：PSNRのBD-rate ≤ -0.5%、SSIM・LPIPS ≤ 0、雑音を見る条件、全runの確認）
- 記述（18本）：同じビットでのPSNRの差の平均は、headの形 +0.0189 dB、理想w(0.5) +0.0422 dB。容器の評価との食い違いの最大 0.0000 dB。SSIMの差の平均 +0.00017、LPIPSの差の平均 -0.00008。R²（交差）の平均：offset 0.305、gaussian_scaling 0.287、feat 0.472
<!-- results:end -->
