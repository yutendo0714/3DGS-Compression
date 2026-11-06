# E011：Orbit-T — 学習する符号化ゲージ（提案書の最初のGo/No-Go）

- 作成：2026-11-06 02:27（目的・仮説・判定基準は結果を見る前に固定） / 状態：完了（事前規則ではH11成立・H11-Q不成立。ただし効果の大きさがseedのばらつきと同程度で、追試E012へ）
- W&B：group `E011`
- 位置付け：Orbitの**学習を伴う最初の検証**。提案書 [ORBIT_GS.md](../proposals/COSA_GS_Research_Proposals_2026-10-15/designs/ORBIT_GS.md) §10 が最初のGo/No-Goとして挙げる、「Gauge QなしCOSA + Δ」と「Qあり」の同一学習予算での比較そのもの。

## 発端

これまでのOrbitの検証（E002、E006、E009）は、どれも学習済みのモデルを後から符号化し直す方法だった。学習済みの特徴は元の座標とスカラーステップに合わせて学習されているので、後から回転すると因子化モデルの混合コストが生じる（E006）。提案の中心命題は、量子化と確率モデルの制約の下で、符号化の座標を**学習の中で**選ぶことにある。

- 提案書§1：「圧縮目的の最適化経路・量子化が研究対象」。
- 提案書§4.2：Q・Δ・確率モデルを同時に学習する。

学習で選ぶ形は、まだ一度も測っていない。

## 方法

実装は [`gsclab.models.cosa_orbit`](../../src/gsclab/models/cosa_orbit.py)（公式float版COSAのサブクラス。学習ループは公式のまま）。

- 符号化の座標：y = Q f。Q = exp(A − Aᵀ) は直交行列で、A は0から始めて確率モデルのネットワークと同じ学習率で学習する。
- チャネル別ステップ：y のチャネル j の coding scale を exp(log s₀ + a_j) とする。a は0から始めて同様に学習する。
- 学習時の扱い：
  - 描画には f̃ = (y + u/s) Q を使う（公式の一様ノイズ代理を y 空間で入れる）。
  - レートは (y − μ)·s + u の離散化Gaussian符号長で測る。特徴の確率モデルは y の μ・σ を予測する。
- 圧縮時の扱い：Q と s を、次の3か所へ畳み込んでから、公式のfloat圧縮器でそのまま符号化する。Q は送らない。
  - 特徴：y·s/s₀
  - 確率モデルの平均出力：×s/s₀
  - 3つの描画MLPの第1層の特徴列：W Qᵀ diag(s₀/s)
- 畳み込みの検証：畳み込みで符号化シンボルと描画MLPの出力が変わらないことをテストした。
- 実装確認：600 iterのスモークテストを、W&Bに記録しない一時出力で行った（復号後のPSNRは30.77 dB）。性能の判断には使わない。

### 系（すべて同じScaffold 15K初期値から、公式の30Kスケジュール、seed 0）

| 記号 | 設定 | 確かめること |
|---|---|---|
| O0 | 公式float（`scaffold_codec.train`） | 基準。λ=0.004はE001の`float_lmb0.004`（同じコード・設定・seed）を使う |
| O1 | `orbit_channel_steps=true` | チャネル別ステップ（対角のゲージ）だけの効果 |
| O3 | `orbit_rotation=true orbit_channel_steps=true` | 回転Qの上乗せ（提案の本体） |

- シーン：deep_blending/playroom。
- λ = 0.001, 0.004, 0.016（高・中・低レート）。投入順は λ=0.004 → 0.016 → 0.001。
- 参考（判定に使わない）：O0 seed 1（λ=0.004）で、seedによるばらつきを見る。
- 学習予算は全系で同じ（30K）なので、「COSA extra-steps」対照は要らない。

## 評価

- 実bitstream（`len(scene.bin)`）と、テスト視点のPSNR・SSIM・LPIPS（公式の最終評価：圧縮→復号→描画）。
- 各系の3点曲線どうしのBD-rate（PCHIP、共通区間）を、PSNR・SSIM・LPIPSのそれぞれで出す。
- 同じλの点どうしは、生のサイズ比とΔPSNR（視点ごとの対応差 ± 標準誤差）も出す。

## 仮説と判定基準（事前固定）

- **H11（Orbitの学習版が効く）**：O3のO0に対するPSNRのBD-rateが −5%以下、かつSSIM・LPIPSのBD-rateが0以下。
- **H11-Q（回転が対角ゲージを上回る）**：O3のO1に対するPSNRのBD-rateが −2%以下で、3つのλのすべてで、同じλのO1の点に対する生のサイズ比 × exp(−k·ΔPSNR)（kは論文float曲線の傾き、E003と同じ換算）が1未満。

判定：

- H11とH11-Qがともに成立 → **Go**。2シーン×3レートとint版への移植を設計する。
- H11だけ成立 → 利得はチャネル別ステップによるもの、と記録する。回転の主張は支持されない。
- H11が不成立 → 提案書の撤退基準（「同一予算比較で実Bitstream改善が消える」）に当たる。全anchor共通のゲージ（Orbitの元の形）はno-goと記録する。そのうえで、anchorごとの基準（Orbit-A、E009）の学習版へ進むかを、O1・O3の結果を見て別のノートで決める。

## 結論（2026-11-06 11:52）

### 事前規則による判定

**H11成立、H11-Q不成立 → 「利得はチャネル別ステップによるもの。回転の主張は支持されない」**。

| 比較 | BD-rate PSNR | BD-rate SSIM | BD-rate LPIPS |
|---|---|---|---|
| O3 vs O0 | −19.27% | −10.33% | −6.30% |
| O1 vs O0 | −12.47% | −7.34% | −2.64% |
| O3 vs O1 | −8.74% | — | — |

O3 vs O1はPSNRのBD-rateが −2%以下を満たした。しかし、λごとの同PSNR換算比が λ=0.001で2.41、0.016で1.09となり、「3つのλすべてで1未満」を満たさなかった。

### この判定はseedのばらつきと区別できない（記述。判定は変えない）

- 公式floatをseed 1で学習し直しただけで、λ=0.004で +0.071 dB、同PSNR換算0.883（−12%）の差が出た。O1 vs O0のBD-rate（−12.5%）は、これと同じ大きさ。
- playroomのRD曲線は、高レート側でほぼ平ら。
  - 本環境のO0では、λ=0.001→0.004で0.31 dBに対してサイズが2.2倍（d ln(サイズ)/dPSNR ≈ 2.5/dB）。
  - 0.05 dBのPSNRの揺れが、BD-rateでは約10%になる。
- 事前規則の −5% はこの雑音より小さく、1 seedの設計では判定に足りなかった（設計の誤り）。
- λごとの同PSNR換算比も、高レートの端では意味を持たない。
  - 論文float曲線の傾きは、PSNR 31.21 dBの位置で21.7/dBある（論文の上2点が2.14 MiB・31.16 dBと3.03 MiB・31.18 dBで、ほぼ平ら）。
  - O3 vs O1のλ=0.001の比2.41は、0.054 dBの差から来ている。

### seedの雑音より大きい観察

- **サイズ**：サイズの雑音は小さい（seed 1 vs 0で +0.3%）。O3は次のとおりで、高レートの2点では全体が小さい。

  | λ | 全体のサイズ（O0比） | PSNRの差 |
  |---|---|---|
  | 0.001 | −3.3% | −0.013 dB |
  | 0.004 | −1.9% | +0.173 dB |
  | 0.016 | +0.3% | −0.065 dB |

- **SSIM・LPIPS**：O3は3つのλすべてで、O0と同等以上だった（seed 1 vs 0の差は ±0.0003・±0.0002）。PSNRだけがλによって揺れる。これはE009（Orbit-A）と同じ傾向。
- **回転を入れると、latentのビットが特徴へ移る**。数値は全体に対する%（λ = 0.001・0.004・0.016）。

  | 系 | anchor latent | 特徴 |
  |---|---|---|
  | O3（回転＋ステップ） | −1.9%・−3.8%・−5.7% | −1.5%・+2.3%・+4.9% |
  | O1（ステップだけ） | ±0.8%以内 | ±0.8%以内 |

  学習した座標では、特徴を直接符号化する方が、latentの文脈で予測するより安くなっていると考えられる。

### 次

seedを増やした追試（[E012](E012_orbit_training_replicates.md)）で、O3の効果がseedの雑音を超えるかを確かめる。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.orbit_training` が自動生成）

**deep_blending/playroom**

| λ | 系 | PSNR | SSIM | LPIPS | 全体 B | 特徴 B | anchors | O0比：サイズ（生） | ΔPSNR（対応差 ± SE） | 同PSNR換算 | W&B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | O0 公式float | 31.212 | 0.9136 | 0.2567 | 2,983,217 | 1,333,806 | 130,112 | — | — | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/t9w1lq5s) |
| 0.001 | O1 チャネル別ステップ | 31.241 | 0.9131 | 0.2578 | 2,979,308 | 1,349,017 | 130,148 | 0.999 | +0.029 ± 0.047 | 0.532 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/pbp9obbw) |
| 0.001 | O3 回転Q＋チャネル別ステップ | 31.199 | 0.9136 | 0.2568 | 2,884,974 | 1,290,599 | 131,868 | 0.967 | -0.013 ± 0.039 | 1.283 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6b8b0dlc) |
| 0.004 | O0 公式float | 30.902 | 0.9084 | 0.2733 | 1,351,557 | 390,054 | 87,777 | — | — | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/aqo0xn1i) |
| 0.004 | O1 チャネル別ステップ | 30.978 | 0.9092 | 0.2725 | 1,349,810 | 384,929 | 87,671 | 0.999 | +0.076 ± 0.076 | 0.871 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/l7msrsor) |
| 0.004 | O3 回転Q＋チャネル別ステップ | 31.075 | 0.9094 | 0.2719 | 1,326,160 | 420,759 | 88,470 | 0.981 | +0.173 ± 0.076 | 0.720 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/w4ucyfrj) |
| 0.016 | O0 公式float | 30.221 | 0.8963 | 0.3042 | 554,669 | 76,903 | 50,135 | — | — | — | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/z83lw959) |
| 0.016 | O1 チャネル別ステップ | 30.269 | 0.8967 | 0.3034 | 550,395 | 71,248 | 50,631 | 0.992 | +0.048 ± 0.047 | 0.959 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3x199zfi) |
| 0.016 | O3 回転Q＋チャネル別ステップ | 30.156 | 0.8972 | 0.3019 | 556,411 | 104,125 | 50,654 | 1.003 | -0.065 ± 0.050 | 1.049 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/a6yyclru) |

参考（seedによるばらつき）：O0 seed 1（λ=0.004）は 30.973 dB / 1,356,101 B。seed 0に対して生のサイズ比 1.003、ΔPSNR +0.071 ± 0.063 dB、同PSNR換算 0.883。

| 比較 | BD-rate PSNR | BD-rate SSIM | BD-rate LPIPS |
|---|---|---|---|
| O1 vs O0 | -12.47% | -7.34% | -2.64% |
| O3 vs O0 | -19.27% | -10.33% | -6.30% |
| O3 vs O1 | -8.74% | -3.27% | -3.82% |

- H11（O3 vs O0：PSNRのBD-rate ≤ −5%、SSIM・LPIPS ≤ 0）：成立
- H11-Q（O3 vs O1：PSNRのBD-rate ≤ −2%、各λの同PSNR換算比 < 1）：不成立（各λの比：λ=0.001 2.411、λ=0.004 0.814、λ=0.016 1.094）
- 判定：利得はチャネル別ステップによるもの（回転の主張は支持されない）

<!-- results:end -->
