# E020：Orbit-Tの回転は、固定したKLTより良いか（SHTC型の対照）

- 作成：2026-11-14 07:56（目的・仮説・判定基準は結果を見る前に固定） / 状態：事前登録
- W&B：group `E020`
- 位置付け：
  - [E013](E013_orbit_g3.md)でH13-Q（回転そのものの寄与、O3 vs O1）が成立した。roomでは、O3 vs O1のPSNR BD-rateが−4.89%だった。
  - 最も近い先行研究のSHTC（arXiv 2505.22908）は、anchorの特徴にデータの共分散から決めるKLTをかける。Orbit-Tの回転は、レートと描画の歪みの勾配で学ぶ。
  - 新規性の主張には、「固定したKLT＋チャネル別ステップ」との比較が要る（[2026-11-10_reco_verdict.md](../research_log/2026-11-10_reco_verdict.md)の02:14の追記）。
  - 学習なしの調査（[2026-11-10_orbit_mechanism.md](../research_log/2026-11-10_orbit_mechanism.md)の§2）：
    - Orbit-Tの得は、文脈の残差のエネルギーを少数の座標に集め、その座標に細かいステップを与えることから来る。
    - 学習前の特徴のKLTの座標でも、特徴そのもののエネルギーは集まっている。そのため、KLTでも得の多くが出る可能性がある（見込みであって、判定基準ではない）。

## 方法

- 実装：[`gsclab.models.cosa_orbit_klt`](../../src/gsclab/models/cosa_orbit_klt.py)（variant `orbit_klt`、2026-11-10に実装・テスト済み）。
  - 特徴をy = B fの座標で符号化する。Bは、読み込み時のScaffold-GSのanchorの特徴の共分散の固有ベクトル（分散の大きい順、各行の最大要素が正）で、学習中は固定。
  - チャネル別ステップはOrbit-Tと同じく学習する。学習する回転は切る。
  - 圧縮では、Qの代わりにBを使い、Orbit-Tと同じく公式のfloatの容器に畳み込む。追加の伝送はない。
- 新しいハイパーパラメータはない。

### 系

| 記号 | 設定 | run |
|---|---|---|
| O0 | 公式float | E013 |
| O1 | `model.orbit_channel_steps=true`（ステップだけ） | E013 |
| O3 | `model.orbit_rotation=true model.orbit_channel_steps=true`（学習する回転＋ステップ） | E013 |
| OK | `--variant orbit_klt`、`model.orbit_klt=true model.orbit_channel_steps=true`（固定したKLT＋ステップ） | **新規** |

- シーン：mipnerf360/room。λ = 0.0006、0.002、0.008。seed 0と1。新規は6 run。
  - roomは、E013で回転の寄与がはっきり出て、曲線の傾きが大きいシーン。
- 投入：tmux `e020`（3本目の枠）。

## 評価と判定基準（事前固定）

- 評価はE013と同じ：
  - 実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS
  - seedの平均で作った3点曲線どうしのBD-rate（PCHIP、共通区間）
  - seedのブートストラップ（2000回、乱数seed 0）の5〜95パーセンタイル
- **H20（学習する回転は、固定したKLTより良い）**：O3 vs OKについて、次の3つをすべて満たす。
  - PSNRのBD-rateが−2%以下（H13-Qと同じ幅）
  - SSIMのBD-rateが0以下
  - LPIPSのBD-rateが0以下
- H20は、OKの6 runが揃った時点で判定する。
- 外れ値は除外しない。

判定：

- H20成立 → 学習する回転は、データの統計で決めるKLTより良い。SHTCとの違い（回転をレート・歪みの勾配で学ぶ）を、新規性の主張に使える。
- H20不成立で、OK vs O1のPSNRのBD-rateが−2%以下 → 「得の主な部分は、エネルギーが集まる座標でステップを割り当てることで、学習する回転はKLTより良くない」と記録する。論文の主張は「公式の容器に畳み込める、学習するステップとKLTの座標」に変わる。学習する回転をKLTから始める形を、別のノートで考える。
- それ以外 → 「KLTはステップだけより良くもなく、学習する回転との差も示せない」と記録する。

記述（判定に使わない）：OK vs O0、OK vs O1（ブートストラップの乱数はseed 1）。streamの割合、生きたlatentのチャネルの数、`decode_check`、Orbit-Tの仕組みの記述（[`gsclab.probes.orbit_basis`](../../src/gsclab/probes/orbit_basis.py)：符号化する座標での残差のエネルギーの集中、ステップの幅）。

## 結果

<!-- results:start -->
<!-- results:end -->
