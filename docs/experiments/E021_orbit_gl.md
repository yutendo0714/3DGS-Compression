# E021：Orbitの次の形 — 一般の線形ゲージ（Orbit-L）と、KLTから始める回転

- 作成：2026-11-17 03:06（目的・仮説・判定基準は結果を見る前に固定） / 状態：事前登録
- W&B：group `E021`
- 位置付け：
  - [E020](E020_orbit_klt.md)でH20は不成立だった（O3 vs OK：PSNR +0.40%、SSIM −3.84%、LPIPS −3.50%）。
    - 事前規則の分岐は「得の主な部分は、エネルギーが集まる座標でのステップの割り当て。学習する回転はKLTより良くない」。
    - 規則は「学習する回転をKLTから始める形を、別のノートで考える」と定めた。これがOKR。
  - Orbit-Tのゲージは、回転と対角のステップ（M = diag(d) Q）だけを使っている。
    - 描画MLPの1層目は特徴を線形に読む。そのため、任意の可逆なMを畳み込める（W ← W M⁻¹）。
    - 理論の見込み：レートは、符号化する座標での残差の共分散Cで決まる。歪みは、描画の感度S ≈ E[JᵀJ]で重み付けされる。高レートでの最適は、M C Mᵀが対角で、同時にM⁻ᵀ S M⁻¹ ∝ I。diag(d) Qでは、CとSが可換なときしか届かない。
    - 学習の中で、一般の可逆なMを学ばせる。これがOL。
  - [E019](E019_orbit_int.md)（整数版）では、roomで得が残り、playroomで消えた。整数版でも、学習された回転とステップはfloat版とほぼ同じだった（[2026-11-17_orbit_verdicts.md](../research_log/2026-11-17_orbit_verdicts.md)）。方法の形を決めてから、整数版と他のシーンへ広げる。

## 方法

- 実装：[`gsclab.models.cosa_orbit_gl`](../../src/gsclab/models/cosa_orbit_gl.py)（variant `orbit_gl`）
  - **OL**：`model.orbit_linear=true`。
    - M = exp(G)。Gは一般のC×C行列で、0から始め、コーデックのネットワークと同じ学習率で学ぶ。
    - 符号化する座標はz = M f。量子化は、COSAの1つのステップ1/s₀。確率モデルの頭は、zの平均と分散を予測する。
    - 学習中の描画は、f + M⁻¹u/s₀（復号したz + u/s₀を戻したもの）を見る。
    - 圧縮では、特徴をzに、3つの描画MLPの1層目の特徴の列をW M⁻¹にする。頭はすでにzを予測しているので変えない。追加の伝送はなく、公式のfloatの復号器のまま。
    - Mは回転、チャネル別の倍率、直交でない混ぜ合わせを含む。そのため、`orbit_rotation`と`orbit_channel_steps`は切る。
  - **OKR**：`model.orbit_klt=true model.orbit_rotation=true model.orbit_channel_steps=true`。
    - Q = exp(A − Aᵀ) B₀。B₀はE020と同じ、読み込み時のScaffold-GSの特徴のKLT。Aは0から始める。
    - E020のOKに、回転の学習を足したもの。
  - 確認済み：
    - テスト：畳み込みで、符号化するシンボルと描画MLPの出力が変わらない。公式のfloatの復号器がstreamを読む。切れば公式と同じ。
    - 試運転（room、λ=0.002、1,000 iter、W&B・台帳なし）：学習 → 畳み込み → 圧縮 → 復号 → 評価が通った。`decode_check`はOK、台帳は`scene.bin`の6,672,861 Bの全体を覆った。1,000 iterで、|G|_F = 0.49（対称部分0.48、歪対称部分0.14）、Mの条件数は1.53。
- 新しいハイパーパラメータはない。

### 系

| 記号 | 設定 | run |
|---|---|---|
| O0 | 公式float | E013 |
| O1 | ステップだけ | E013 |
| O3 | 学習する回転＋ステップ（Orbit-T） | E013 |
| OK | 固定したKLT＋ステップ | E020 |
| OL | `--variant orbit_gl`、`model.orbit_linear=true`（一般の線形ゲージ、恒等から） | **新規** |
| OKR | `--variant orbit_gl`、`model.orbit_klt=true model.orbit_rotation=true model.orbit_channel_steps=true`（KLTから始める回転＋ステップ） | **新規** |

- シーン：mipnerf360/room。λ = 0.0006、0.002、0.008。seed 0と1。新規は12 run。
  - roomは、E013で回転の寄与がはっきり出て、E020でKLTと比べたシーン。
- 投入：3本のキュー（tmux `e021a`・`e021b`・`e021c`）。

## 評価と判定基準（事前固定）

- 評価はE013・E020と同じ：
  - 実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS
  - seedの平均で作った3点曲線どうしのBD-rate（PCHIP、共通区間）
  - seedのブートストラップ（2000回）の5〜95パーセンタイル
- **H21-L（一般の線形ゲージは、回転＋ステップより良い）**：OL vs O3について、次の3つをすべて満たす。ブートストラップの乱数はseed 0。
  - PSNRのBD-rateが−2%以下
  - SSIMのBD-rateが0以下
  - LPIPSのBD-rateが0以下
- **H21-K（KLTの上で回転を学ぶと、KLTより良い）**：OKR vs OKについて、同じ3つ。乱数はseed 1。
- それぞれ、その系の6 runが揃った時点で判定する。外れ値は除外しない。

判定：

- H21-L成立 → OLを、Orbitの方法にする（O3と置き換える）。次は、整数版（F2の上）への移植と、シーンを増やした評価を、別のノートで設計する。
- H21-K成立 → 「KLTの上で学ぶ回転は、KLTより良い」と記録する（SHTCとの線引きに使う）。
  - さらに、OKR vs O3の3指標のBD-rateがすべて0以下なら、OKRを方法の候補にする。そうでなければ、方法はO3のまま。
- 両方成立 → OL vs OKRのPSNRのBD-rateが0以下ならOL、そうでなければOKRを方法にする。KLTから始めるOL（`orbit_linear`＋`orbit_klt`）を、別のノートで考える。
- どちらも不成立 → O3（Orbit-T）を方法のまま残す。「一般の線形ゲージも、KLTからの開始も、Orbit-Tを改善しない」と記録する。次は、O3をより多くのシーンで評価する設計と、ReCoの次の形（ReCo-S）に進む。

記述（判定に使わない。乱数はseed 2）：
- OL vs O0、OL vs OK、OKR vs O3、OL vs OKR。
- streamの割合、生きたlatentのチャネル、`decode_check`。
- Mの条件数、Gの対称部分と歪対称部分の大きさ、[`gsclab.probes.orbit_basis`](../../src/gsclab/probes/orbit_basis.py)による仕組みの記述。

## 結果

<!-- results:start -->
（runの完了後に`python -m gsclab.analysis.orbit_gl`が書く）
<!-- results:end -->
