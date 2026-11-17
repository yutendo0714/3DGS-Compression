# E019：Orbit Phase 2 — 整数版（F2の上）でのOrbit-T

- 作成：2026-11-14 07:55（目的・仮説・判定基準は結果を見る前に固定） / 状態：完了（playroomは2026-11-15 20:22、roomは2026-11-16 10:25に完了。結論は下）
- W&B：group `E019`
- 位置付け：[E013](E013_orbit_g3.md)でH13・H13-Qがともに成立し、事前規則どおりPhase 2（int版への移植）へ進む。
  - E013の規則：「土台は崩壊の無いQATのF2（E004）、2シーン×3レート、復号シンボルのビット一致検査」。
  - COSA-GSの整数版は、機種をまたいでビット一致で復号できる、論文の主な形。float版での得が、量子化を模した学習（QAT）と整数の確率モデルの上でも残るかを確かめる。

## 方法

- 実装：[`gsclab.models.cosa_orbit_int`](../../src/gsclab/models/cosa_orbit_int.py)（variant `orbit_int`）。2026-11-10に実装・テスト・試運転済み（[2026-11-10_orbit_mechanism.md](../research_log/2026-11-10_orbit_mechanism.md)の§1）。
  - 学習：Orbit-T（学習する回転Qとチャネル別ステップ）を、公式の整数版のQATと、E004のF2（`latent_context_rounding`）の上で行う。
  - 圧縮：回転とステップを公式の整数版の容器に畳み込む。特徴の確率モデルの最後の層は、平均を出す行の重み・biasと、そのint8の重みのスケールをs/s₀倍する（int8の重みは畳み込む前と同じ）。追加の伝送はなく、公式の整数版の復号器がそのまま使える。
- 新しいハイパーパラメータはない。設定はE004のF2とE013のO3を合わせたもの。

### 系

| 記号 | 設定 | run |
|---|---|---|
| F2 | `--variant xint`、`model.latent_context_rounding=true model.observer_log_every=100`（E004と同じ） | playroom：E004のseed 0（3λ）とseed 1（λ=0.004）を使い、seed 1のλ=0.001・0.016を**新規**。room：**新規**6 run |
| OI | `--variant orbit_int`、F2の設定＋`model.orbit_rotation=true model.orbit_channel_steps=true` | **新規**：2シーン×3λ×2 seed |

- シーンとλ：
  - deep_blending/playroom：λ = 0.001、0.004、0.016（H12のシーン）
  - mipnerf360/room：λ = 0.0006、0.002、0.008（E013で、回転の寄与がはっきり出たシーン）
- seed：0と1。新規は計20 run（playroom 8、room 12）。
- `observer_log_every`は記録だけで、学習を変えない（E004と同じにそろえる）。
- 投入：2本のキュー（tmux `e019a`＝playroom、`e019b`＝room）。3本目の枠は、Phase C（公式int版のベースライン、tmux `chain`）が使い続ける。

## 評価と判定基準（事前固定）

- 評価はE012・E013と同じ：
  - 実bitstreamのサイズと、テスト視点のPSNR・SSIM・LPIPS（整数の復号器で復号したモデル）
  - シーンごとに、seedの平均で作った3点曲線どうしのBD-rate（PCHIP、共通区間）
  - seedのブートストラップ（セルごとにseedを復元抽出、2000回、乱数seed 0）の5〜95パーセンタイル
- **H19（Orbit-Tの得は整数版でも残る）**：OI vs F2について、**2シーンとも**次の3つをすべて満たす。
  - PSNRのBD-rateが−5%以下
  - そのブートストラップの95パーセンタイルが0未満
  - SSIMとLPIPSのBD-rateがともに0以下
- H19は、2シーンの24 run（新規20＋E004の4）が揃った時点で判定する。
- 外れ値は除外しない。

判定：

- H19成立 → Orbit-Tは整数版でも効く。Phase 3（全シーンでの評価、整数版）を別のノートで設計する。
- H19不成立だが、2シーンとも3指標のBD-rateがすべて0以下 → 「整数版では小さい改善」と記録する。QATとの相互作用（観測器、畳み込み、latentの崩れ）を、streamの記述から調べる。
- それ以外 → 「整数版への移植で得が失われる」と記録し、原因を調べる。

記述（判定に使わない）：

- OI vs 公式int（E001のseed 0）、F2 vs 公式int。
- streamの割合、生きたlatentのチャネルの数（streamが2,000 B以上）。
- 復号の確認：
  - `gsclab.analysis.decode_check`：学習した値と復号した値が、全属性で半ステップ以内か。
  - ビット一致：`scene.bin`を別のプロセスで復号し直し、学習の最後の復号（`point_cloud/decoded.ply`、`decoded_mask.pt`）とビット単位で同じか。道具は[`gsclab.analysis.int_redecode`](../../src/gsclab/analysis/int_redecode.py)（2026-11-17に用意）。
- Orbit-Tの仕組みの記述（[`gsclab.probes.orbit_basis`](../../src/gsclab/probes/orbit_basis.py)）：残差のエネルギーの集中、ステップの幅。floatのO3と比べる。

## 結論（2026-11-17 03:14）

- **判定：H19不成立（playroomで満たさず、roomで満たす） → 事前規則の分岐「整数版への移植で得が失われる（原因を調べる）」**。
  - OI vs F2（BD-rate、5〜95パーセンタイル）：
    - playroom：PSNR +1.53%（−3.64%〜+7.11%）、SSIM +0.32%（−6.25%〜+6.03%）、LPIPS +0.45%（−5.47%〜+6.41%）
    - room：PSNR −7.58%（−9.69%〜−4.96%）、SSIM −9.31%（−10.73%〜−7.78%）、LPIPS −9.29%（−10.62%〜−7.92%）
  - roomでは、float版（E013のO3 vs O0：PSNR −8.37%）とほぼ同じ大きさの得が残った。playroomでは得が見えない（区間は0をまたぐ）。
  - 3指標とも0以下という「小さい改善」の分岐も、playroomの3指標がすべて正なので当たらない。
- 復号の確認（記述）：
  - `decode_check`：全24 run（OI 12、F2 12。E004の4 runを含む）でOK。
  - ビット一致：全24 runで、`scene.bin`を別のプロセスで、**公式の**整数版の復号器（`scaffold_codec_int`のクラス）で復号し直した。`decoded.ply`・3つの描画MLP・`decoded_mask.pt`が、学習の最後の復号とビット単位で一致した（[`gsclab.analysis.int_redecode`](../../src/gsclab/analysis/int_redecode.py)）。
  - 公式の整数の演算はCUDAのカーネル（`int_nn_ops`）なので、CPUでの復号は試せない。
- W&B：
  - OI playroom：[λ=0.001 seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/23ytofse)、[λ=0.001 seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/exjv53lx)、[λ=0.004 seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ylfb3mqo)、[λ=0.004 seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/o0mwndm0)、[λ=0.016 seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hvwv03xn)、[λ=0.016 seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/79e9kv1m)
  - OI room：[λ=0.0006 seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zorovy7y)、[λ=0.0006 seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/cyy429il)、[λ=0.002 seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ik76kvsw)、[λ=0.002 seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mmc9to42)、[λ=0.008 seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mu5bx0ih)、[λ=0.008 seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/adwiyqf7)
  - F2（新規）playroom：[λ=0.001 seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pyntm89d)、[λ=0.016 seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/oczglppz)。room：[λ=0.0006 seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mc479u3p)、[λ=0.0006 seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/m9i9cfkz)、[λ=0.002 seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/1ud0if1t)、[λ=0.002 seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pmz1jkpm)、[λ=0.008 seed 0](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/rqise0of)、[λ=0.008 seed 1](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/38mb8myb)
- **同じλでの差**（OI − F2、seed平均。特徴・latentは全体に対する%のポイント差）：

  | シーン | λ | 全体のサイズ | PSNR | SSIM | LPIPS | 特徴 | latent |
  |---|---|---|---|---|---|---|---|
  | playroom | 0.001 | −2.9% | +0.043 dB | +0.0006 | −0.0007 | −0.88 | −0.61 |
  | playroom | 0.004 | −3.0% | −0.030 dB | −0.0004 | +0.0014 | −0.31 | −1.26 |
  | playroom | 0.016 | +1.0% | −0.014 dB | +0.0012 | −0.0024 | +6.05 | −3.97 |
  | room | 0.0006 | −4.1% | +0.017 dB | +0.0003 | −0.0008 | −2.80 | +0.41 |
  | room | 0.002 | −4.5% | +0.024 dB | +0.0010 | −0.0026 | −3.92 | +0.53 |
  | room | 0.008 | −4.6% | +0.034 dB | +0.0012 | −0.0022 | −1.64 | −1.28 |

- **原因の調査**（学習なし、記述）：
  - 学習された回転とステップは、整数版でもfloat版と同じだった（[`gsclab.probes.orbit_basis`](../../src/gsclab/probes/orbit_basis.py)、playroom λ=0.004、floatはE011・E012のseed 0・1）：

    | | float O3 | 整数 OI |
    |---|---|---|
    | \|A − Aᵀ\|_F | 6.47・6.40 | 6.50・6.61 |
    | 特徴の分散のうち、Qの座標の上位4軸の割合 | 60.9%・55.0% | 56.6%・60.0% |
    | ステップの倍率dの範囲 | 0.37〜2.14・0.44〜2.16 | 0.43〜2.19・0.43〜2.09 |
    | Spearman（d、座標の分散） | +0.86・+0.89 | +0.87・+0.90 |

    - roomのλ=0.002（seed 0）も同じ：dの範囲はfloat 0.48〜2.64、整数 0.39〜2.75。Spearmanは+0.93と+0.92。
  - 同じλでのサイズの削減も、float版と同じくらい残った。playroomでは、整数が−2.9%・−3.0%・+1.0%、float（E012のO3 − O0）が−2.8%・−2.1%・−0.8%。
  - 違いはPSNRに出た。playroomの同じλでの差は+0.043・−0.030・−0.014 dB。
    - 同じ系・同じλの2 seedの差は、0.003〜0.18 dB。PSNRの差はこれより小さい。
    - floatのE012でも、O3のPSNRの得は+0.028・+0.094・+0.043 dBだった。λ=0.004ではseed 0と2（+0.17・+0.14 dB）、λ=0.016ではseed 2（+0.17 dB）が大きく効いていた。
    - playroomの曲線は平ら（5.5倍のレートで約1.1 dB）。そのため、0.05 dBの差がBD-rateでは数%になる。
  - 読み取り：
    - 整数版への移植で、Orbit-Tの仕組み（座標とステップ）とサイズの削減は失われていない。QATとの相互作用の跡は見つからなかった。
    - playroomでBD-rateに得が出なかったのは、同じλでのPSNRの差が、seedによる揺れより小さいためと考えられる。
    - ただし、これは2 seedの記述である。「整数版でもplayroomで得がある」とは言えない。
- 記述（判定に使わない）：公式int（E001、seed 0）との比較。
  - playroom：F2 −21.10%、OI −18.96%（PSNR）。F2の得は主に、公式intのlatentの崩壊（λ=0.004で生きたlatentが0本）を直したことから来る。
  - room：F2 +6.59%、OI −1.28%（PSNR）。SSIMはF2 −1.60%・OI −10.75%、LPIPSはF2 −2.34%・OI −11.43%。roomでは、F2はPSNRで公式intより悪く、Orbit-Tがそれを取り戻す。
- **次**：
  - H19が不成立なので、事前規則のPhase 3（全シーン、整数版）は始めない。
  - Orbitの方法の形を[E021](E021_orbit_gl.md)（OL・OKR、float）で決める。その後、整数版での評価を、シーンを増やし、seedの揺れを見込んだ判定で、別のノートで設計する。playroomのように曲線が平らなシーンでは、2 seedで±5%程度の差は判定できない。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.orbit_int` が自動生成）

**deep_blending/playroom**

| λ | 系 | 完了seed | PSNR 平均 | SSIM 平均 | LPIPS 平均 | 全体 B 平均 | latent % | 特徴 % | 生きたlatentのチャネル（seedごと） |
|---|---|---|---|---|---|---|---|---|---|
| 0.001 | F2 | 2/2 | 31.200 | 0.9131 | 0.2574 | 2,970,573 | 6.12 | 44.39 | [4, 4] |
| 0.001 | OI | 2/2 | 31.242 | 0.9137 | 0.2566 | 2,885,530 | 5.52 | 43.51 | [4, 4] |
| 0.001 | 公式int（E001、seed 0） | 1/1 | 31.121 | 0.9134 | 0.2575 | 3,063,987 | 3.88 | 48.43 | [4] |
| 0.004 | F2 | 2/2 | 30.974 | 0.9082 | 0.2735 | 1,356,440 | 9.52 | 30.16 | [4, 4] |
| 0.004 | OI | 2/2 | 30.944 | 0.9079 | 0.2749 | 1,315,376 | 8.26 | 29.85 | [4, 4] |
| 0.004 | 公式int（E001、seed 0） | 1/1 | 30.907 | 0.9084 | 0.2746 | 1,567,792 | 0.01 | 47.25 | [0] |
| 0.016 | F2 | 2/2 | 30.074 | 0.8947 | 0.3069 | 542,539 | 11.84 | 14.56 | [4, 2] |
| 0.016 | OI | 2/2 | 30.060 | 0.8959 | 0.3045 | 547,865 | 7.87 | 20.62 | [4, 3] |
| 0.016 | 公式int（E001、seed 0） | 1/1 | 29.982 | 0.8946 | 0.3054 | 612,633 | 8.17 | 17.43 | [2] |

| 比較 | PSNR（5〜95%） | SSIM（5〜95%） | LPIPS（5〜95%） |
|---|---|---|---|
| OI vs F2 | +1.53%（-3.64% 〜 +7.11%） | +0.32%（-6.25% 〜 +6.03%） | +0.45%（-5.47% 〜 +6.41%） |

記述（公式intはseed 0だけなので区間なし）：F2 vs 公式int：PSNR -21.10%・SSIM -12.71%・LPIPS -14.70%、OI vs 公式int：PSNR -18.96%・SSIM -12.40%・LPIPS -14.40%

**mipnerf360/room**

| λ | 系 | 完了seed | PSNR 平均 | SSIM 平均 | LPIPS 平均 | 全体 B 平均 | latent % | 特徴 % | 生きたlatentのチャネル（seedごと） |
|---|---|---|---|---|---|---|---|---|---|
| 0.0006 | F2 | 2/2 | 32.154 | 0.9258 | 0.2049 | 4,143,484 | 4.65 | 51.63 | [3, 4] |
| 0.0006 | OI | 2/2 | 32.170 | 0.9262 | 0.2040 | 3,974,790 | 5.05 | 48.83 | [4, 4] |
| 0.0006 | 公式int（E001、seed 0） | 1/1 | 32.131 | 0.9259 | 0.2051 | 4,185,071 | 2.42 | 54.61 | [2] |
| 0.002 | F2 | 2/2 | 31.753 | 0.9147 | 0.2344 | 2,101,464 | 5.82 | 44.16 | [2, 4] |
| 0.002 | OI | 2/2 | 31.777 | 0.9157 | 0.2318 | 2,007,003 | 6.35 | 40.24 | [4, 4] |
| 0.002 | 公式int（E001、seed 0） | 1/1 | 31.835 | 0.9151 | 0.2340 | 2,180,652 | 3.27 | 47.47 | [3] |
| 0.008 | F2 | 2/2 | 30.771 | 0.8908 | 0.2855 | 759,792 | 10.00 | 29.17 | [4, 4] |
| 0.008 | OI | 2/2 | 30.805 | 0.8920 | 0.2833 | 724,650 | 8.72 | 27.54 | [4, 4] |
| 0.008 | 公式int（E001、seed 0） | 1/1 | 30.753 | 0.8913 | 0.2844 | 784,867 | 3.35 | 34.94 | [1] |

| 比較 | PSNR（5〜95%） | SSIM（5〜95%） | LPIPS（5〜95%） |
|---|---|---|---|
| OI vs F2 | -7.58%（-9.69% 〜 -4.96%） | -9.31%（-10.73% 〜 -7.78%） | -9.29%（-10.62% 〜 -7.92%） |

記述（公式intはseed 0だけなので区間なし）：F2 vs 公式int：PSNR +6.59%・SSIM -1.60%・LPIPS -2.34%、OI vs 公式int：PSNR -1.28%・SSIM -10.75%・LPIPS -11.43%

（生きたlatentのチャネル：streamが2,000 B以上）

- H19（OI vs F2：2シーンとも、PSNR BD ≤ −5%、その95パーセンタイル < 0、SSIM・LPIPS ≤ 0）：不成立（playroom 満たさない、room 満たす）
- 判定：**整数版への移植で得が失われる**（原因を調べる）

<!-- results:end -->
