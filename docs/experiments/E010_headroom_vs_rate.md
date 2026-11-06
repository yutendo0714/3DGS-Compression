# E010：3案の上限のレート依存性（各案が狙うべきレート域を探す）

- 作成：2026-11-06 02:16（目的・仮説・判定規則は結果を見る前に固定） / 状態：完了（どの案も「レート域でGo」に届かない。Setは低レートほど上限が大きく、deep_blendingの最低レートで6.3%・6.1%）
- W&B：group `E010`（job_type `analysis`）
- 位置付け：[研究計画 §4b（Phase 1R）](../RESEARCH_PLAN.md)。3案の学習を伴うPilotの対象レートを決めるための測定。

## 発端

G1（[E002](E002_pilot0_headroom.md)）は、各シーンの中レート1点（λ=0.004または0.002）だけで判定した。3案が効くと考えられるレート域は、それぞれ違う。

- ReCo：提案書が主張しているのは高PSNR側（RECO_GS.md §10）。
- Set：対象のmask・offsetは、低レートほど全体に占める割合が大きい（E001のledgerではdrjohnsonのmaskが λ=0.001で2.5%、λ=0.016で6.6%）。
- Orbit：特徴streamは、高レートほど割合が大きい（49%→15%）。

中レートの1点で上限が5%未満でも、ほかのレートで5%を超える可能性はある。そこで、E001のRD曲線（5点）すべてで同じ上限を測る。

## 方法（学習なし、E002と同じ定義）

- 測定：`gsclab.probes.pilot0`（E002と同じコード。`--exp E010`で出力先とW&Bのgroupだけを変える）。
- 母集団（判定に使う）：E001の公式int版で、5点の曲線が揃っている8シーン。
  - deep_blending：playroom、drjohnson（λ = 0.001〜0.016）
  - mipnerf360：bicycle、garden、room、bonsai、counter、flowers（λ = 0.0006〜0.008）
  - 計40 run
- 参考（判定に使わない）：
  - E004のF2の10 run（deep_blending、latentが健全なモデル）
  - 判定後に揃ったE001の曲線（kitchenなど）
- 各案の上限（全体ビットに対する%、E002と同じ定義）：
  - **Set**：slotラベル情報 H(pattern)−H(K) ＋ 順序情報の上界 Σlog₂(K!)。
  - **ReCo-A**：k-means平均シフトoracle（M = 16/64/256、anchor単位・8³・16³ブロック単位）の最良の正味節約。indexと辞書の費用は差し引く。
  - **Orbit**：標準化残差のGaussian TC。ステップ再配分の上限は、E002の追加分析3（数値誤差に支配されて再現しない）と追加分析4（実測で利得なし）に従い、判定から外す。値は記録だけする。

## 仮説

- **H10-Set**：Setの上限は低レートほど大きく、最も低いレートの点で5%以上になるシーンが半数（4/8）以上ある。
- **H10-ReCo**：ReCo-Aの上限は高レートほど大きく、最も高いレートの点で5%以上になるシーンが半数以上ある。
- **H10-Orbit**：どれかのレートの点で、OrbitのTCが5%以上になるシーンが半数以上ある。

## 判定規則（事前固定）

- 各案について、レートの順位 j（1 = 最高レート、…、5 = 最低レート）ごとに、上限 ≥ 5% のシーン数を数える。
- どれかの j で4/8シーン以上 → その案の学習Pilotは、そのレート域（j と隣の点）を対象にする（「レート域でGo」）。
- どの j でも4/8シーンに届かない場合 → 各案の上限の最大値と、それが出たレートを記録する。その案の学習Pilotに進むなら、上限が捉えない仕組み（学習による表現の変化など）を根拠として、Pilotのノートに書く（§4bの規則）。
- 上限は、学習済みのCOSAの表現に対する特定の仕組みの上界であって、利得の予測ではない。

## 背景：学習なしの追加の探索（2026-11-06、事前登録なし、どの判定にも使わない）

COSAは、属性の確率を予測する文脈を、そのanchor自身の座標（座標MLP）と自身のlatentだけから作る。近傍anchorの幾何は、どの属性の文脈にも入っていない。座標は属性より先に復号されるので、近傍の幾何は追加ビットなしで使える。それがどれだけ効くかを、2つの方法で見た。対象はdrjohnson λ=0.004（E001）と、一部はgarden λ=0.002（E001）。

1. **offsetを近傍anchorの局所座標系（PCAの法線・接線）で符号化**（Orbitの「符号化座標の選択」とSetの「局所幾何の符号化」を合わせた形）。
   - COSAの予測平均を引いて、σの二乗平均で正規化した残差の分散を比べた。drjohnson（k=16）は次のとおり。

     | 座標系 | 分散（各軸） |
     |---|---|
     | 世界座標 | 0.90・1.20・0.96 |
     | 局所座標（法線・接線・接線） | 0.60・1.19・1.27 |

   - 最も平坦な4分の1のanchorでは、法線方向の分散が0.33だった。
   - 高レート近似で換算すると、active offset 1個あたり約0.1ビットで、全体の約0.2%。
   - gardenでは、世界座標の軸がすでに地面の向きを捉えていて、局所座標系の方が少し悪かった。
2. **近傍の幾何の記述量を、各streamの文脈に加える**。記述量は、近傍距離、局所PCAの固有値と法線、重心のずれ。
   - 標準化残差の線形予測（半分のanchorで当てはめ、残り半分で評価）の決定係数R²は、position scaling 0.175、Gaussスケール ≤ 0.05、latent ≤ 0.05、特徴 ≤ 0.01だった。
   - Gaussian近似で、合計しても全体の約0.3%。
   - 有効offset数Kについても、R²は0.047だった。

**結論（探索）**：近傍の幾何は、学習済みのCOSAの文脈（座標MLP＋latent）がすでに捉えている。これまでの学習なしの測定と同じく、学習済みの表現に後から加えられる文脈は小さい。

## 結論（2026-11-06 11:52）

- **判定：3案とも「レート域でGo」に届かない**（事前規則：どれかのレート順位で8シーン中4シーン以上が上限 ≥ 5%）。
- **Set**：
  - 上限はほぼすべてのシーンで低レートほど大きい（H10-Setの前半は成り立つ）。
  - 最低レートの点で5%を超えたのは、deep_blendingの2シーンだけだった（drjohnson 6.34%、playroom 6.07%）。Mip-NeRF 360の最低レート（λ=0.008）では1.8〜4.6%で、2/8にとどまった。
  - deep_blendingの最低λ（0.016）はMip-NeRF 360の最低λより低いレート側にある。
  - 崩壊しないF2のrun（参考）では、λ=0.016で4.8%・4.9%だった。
- **ReCo-A**：
  - 提案書が主張する高PSNR側でも、上限はマイナスだった（最高レートの点で −0.04〜−0.38%）。H10-ReCoは不成立。
  - 正の値は、latentが崩壊したplayroom（λ=0.004・0.008：2.1%・3.3%）だけだった。
- **Orbit（TC）**：最大3.71%で、これも崩壊したplayroomのλ=0.008。それ以外はどのレートでも1.7%以下。
- ステップ再配分の上限（除外した量）は、λ=0.008で35.6%（garden）になるなど不安定だった。E002の追加分析3（数値誤差に支配される）と同じ挙動。
- 含意（判定とは別）：
  - 学習なしの上限で最も大きいのは、低レートのSet（mask・offsetの割合が増える）。
  - 学習版のSetのPilotは、低レート側（deep_blending λ=0.008〜0.016）を主な対象にするのが合理的。

## 結果

<!-- results:start -->
### 集計（`python -m gsclab.analysis.rate_sweep` が自動生成。値は全体ビットに対する上限%）

λは左ほど高レート（j = 1）。Setはラベル＋順序、ReCo-Aは最良の正味節約、OrbitはTCのみ。

**E001 deep_blending/drjohnson**

| λ | 全体 B | mask % | offset % | 特徴 % | latent % | **Set** | **ReCo-A** | **Orbit TC** | （ステップ上限、除外） | W&B |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 3,715,612 | 2.4 | 27.2 | 48.9 | 3.3 | 1.16+1.45 = **2.61** | **-0.04**（16³, M=16） | **0.53** | 0.91 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8traqugu) |
| 0.002 | 2,653,821 | 2.9 | 27.8 | 44.0 | 3.8 | 1.45+1.52 = **2.97** | **-0.05**（8³, M=16） | **0.66** | 0.83 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q4l7kre2) |
| 0.004 | 1,750,595 | 3.7 | 29.9 | 35.8 | 4.2 | 1.86+1.74 = **3.60** | **0.09**（8³, M=16） | **0.82** | 1.63 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9euhnny9) |
| 0.008 | 1,141,073 | 4.7 | 30.9 | 26.9 | 3.6 | 2.45+2.11 = **4.55** | **0.33**（8³, M=16） | **1.03** | 6.71 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/68wm9vpd) |
| 0.016 | 761,942 | 6.3 | 28.2 | 15.2 | 7.6 | 3.02+3.31 = **6.34** | **-0.13**（16³, M=16） | **1.25** | 21.05 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/jrjotegm) |

**E001 deep_blending/playroom**

| λ | 全体 B | mask % | offset % | 特徴 % | latent % | **Set** | **ReCo-A** | **Orbit TC** | （ステップ上限、除外） | W&B |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 3,063,987 | 2.5 | 26.3 | 48.4 | 3.9 | 1.31+1.32 = **2.64** | **-0.04**（16³, M=16） | **0.56** | 0.33 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/as64sjas) |
| 0.002 | 2,110,357 | 3.1 | 27.6 | 41.5 | 5.2 | 1.64+1.45 = **3.09** | **-0.08**（16³, M=16） | **0.54** | 0.37 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/k7yjakqe) |
| 0.004 | 1,567,792 | 3.2 | 25.2 | 47.3 | 0.0 | 1.72+1.35 = **3.06** | **2.13**（8³, M=64） | **2.77** | 0.48 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/psfz3ti1) |
| 0.008 | 1,082,175 | 4.3 | 26.1 | 38.0 | 0.0 | 2.22+2.01 = **4.23** | **3.33**（8³, M=64） | **3.71** | 2.67 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ru68zgrl) |
| 0.016 | 612,633 | 6.1 | 24.9 | 17.4 | 8.2 | 3.16+2.91 = **6.07** | **-0.25**（16³, M=16） | **1.34** | 9.44 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/flviq1bm) |

**E001 mipnerf360/bicycle**

| λ | 全体 B | mask % | offset % | 特徴 % | latent % | **Set** | **ReCo-A** | **Orbit TC** | （ステップ上限、除外） | W&B |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0006 | 11,120,570 | 2.3 | 21.2 | 55.6 | 2.1 | 1.29+0.62 = **1.91** | **-0.26**（16³, M=64） | **0.56** | 0.29 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/n9o3t861) |
| 0.001 | 7,491,941 | 2.5 | 21.2 | 51.0 | 3.2 | 1.47+0.56 = **2.03** | **-0.32**（16³, M=16） | **0.51** | 1.49 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/z2coxysq) |
| 0.002 | 4,150,854 | 2.6 | 20.0 | 47.2 | 4.0 | 1.50+0.46 = **1.96** | **-0.30**（16³, M=16） | **0.72** | 0.51 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8r4k82z5) |
| 0.004 | 2,274,473 | 3.3 | 19.6 | 37.8 | 5.9 | 2.14+0.44 = **2.58** | **-0.47**（16³, M=16） | **1.11** | 0.71 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/vzsi4gdo) |
| 0.008 | 1,799,585 | 4.9 | 19.7 | 19.6 | 10.1 | 2.54+0.98 = **3.52** | **-1.34**（16³, M=16） | **1.71** | 10.82 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/3sr0tj3r) |

**E001 mipnerf360/bonsai**

| λ | 全体 B | mask % | offset % | 特徴 % | latent % | **Set** | **ReCo-A** | **Orbit TC** | （ステップ上限、除外） | W&B |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0006 | 5,071,779 | 1.7 | 18.9 | 54.8 | 3.1 | 0.71+0.55 = **1.26** | **-0.29**（16³, M=64） | **0.73** | 0.88 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sugg7lop) |
| 0.001 | 3,992,806 | 1.8 | 19.2 | 51.7 | 3.1 | 0.78+0.53 = **1.31** | **-0.30**（16³, M=16） | **0.74** | 0.97 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ar4cgha8) |
| 0.002 | 2,693,311 | 2.0 | 19.8 | 45.1 | 4.2 | 0.88+0.53 = **1.41** | **-0.45**（16³, M=16） | **0.73** | 1.73 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/19cd6ds3) |
| 0.004 | 1,813,771 | 2.5 | 20.1 | 38.2 | 5.3 | 1.17+0.59 = **1.76** | **-0.69**（16³, M=16） | **0.75** | 3.60 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sdgqywes) |
| 0.008 | 1,028,087 | 2.6 | 18.6 | 32.6 | 6.4 | 1.34+0.49 = **1.83** | **-0.95**（16³, M=16） | **0.67** | 10.11 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ii2sjjkc) |

**E001 mipnerf360/counter**

| λ | 全体 B | mask % | offset % | 特徴 % | latent % | **Set** | **ReCo-A** | **Orbit TC** | （ステップ上限、除外） | W&B |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0006 | 5,758,838 | 1.9 | 20.2 | 59.3 | 2.0 | 0.98+0.75 = **1.74** | **-0.14**（16³, M=64） | **0.39** | 0.45 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/6a26t1r6) |
| 0.001 | 4,651,617 | 2.0 | 19.7 | 58.7 | 1.8 | 1.06+0.73 = **1.78** | **-0.11**（16³, M=64） | **0.52** | 0.44 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/28tkkmkk) |
| 0.002 | 3,303,991 | 2.2 | 18.4 | 57.6 | 2.0 | 1.18+0.63 = **1.82** | **0.00**（16³, M=16） | **0.67** | 7.57 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/r30xvslv) |
| 0.004 | 2,063,790 | 2.4 | 18.0 | 53.1 | 2.8 | 1.35+0.60 = **1.95** | **-0.17**（16³, M=16） | **0.79** | 0.80 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/5y2s6seq) |
| 0.008 | 1,159,067 | 2.6 | 16.5 | 48.5 | 3.5 | 1.56+0.48 = **2.04** | **-0.27**（16³, M=16） | **0.90** | 1.17 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8kowrobi) |

**E001 mipnerf360/flowers**

| λ | 全体 B | mask % | offset % | 特徴 % | latent % | **Set** | **ReCo-A** | **Orbit TC** | （ステップ上限、除外） | W&B |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0006 | 10,456,583 | 2.7 | 24.5 | 54.8 | 1.7 | 1.68+1.01 = **2.69** | **-0.31**（16³, M=64） | **0.36** | 0.09 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/4ntzz4se) |
| 0.001 | 7,745,796 | 2.9 | 24.3 | 53.2 | 2.0 | 1.84+0.97 = **2.81** | **-0.36**（16³, M=16） | **0.35** | 0.11 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/er2q1qo0) |
| 0.002 | 4,995,917 | 3.5 | 24.5 | 47.4 | 1.9 | 2.26+0.90 = **3.16** | **-0.86**（16³, M=64） | **0.52** | 0.43 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mta6wr5c) |
| 0.004 | 2,928,415 | 3.6 | 23.1 | 44.9 | 2.9 | 2.34+0.76 = **3.10** | **-0.63**（16³, M=16） | **0.41** | 0.63 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/faaomqeq) |
| 0.008 | 1,917,163 | 5.5 | 22.2 | 34.7 | 4.8 | 3.68+0.96 = **4.64** | **-1.08**（16³, M=16） | **0.67** | 1.90 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hpigdous) |

**E001 mipnerf360/garden**

| λ | 全体 B | mask % | offset % | 特徴 % | latent % | **Set** | **ReCo-A** | **Orbit TC** | （ステップ上限、除外） | W&B |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0006 | 11,932,840 | 2.7 | 23.8 | 55.6 | 1.5 | 1.73+1.01 = **2.74** | **-0.38**（16³, M=64） | **0.30** | 0.16 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/tqc4iqn4) |
| 0.001 | 8,516,790 | 2.9 | 22.3 | 54.7 | 2.0 | 1.83+0.83 = **2.65** | **-0.30**（16³, M=16） | **0.33** | 0.17 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/hkgecrj0) |
| 0.002 | 4,632,598 | 3.1 | 19.9 | 52.3 | 2.5 | 2.05+0.56 = **2.62** | **-0.37**（16³, M=16） | **0.45** | 0.37 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8dabw503) |
| 0.004 | 2,472,074 | 3.5 | 20.0 | 41.3 | 4.9 | 2.40+0.45 = **2.85** | **-0.69**（16³, M=16） | **0.45** | 3.98 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/spxm481q) |
| 0.008 | 1,563,343 | 4.6 | 21.5 | 29.2 | 5.7 | 3.26+0.56 = **3.82** | **-1.35**（16³, M=16） | **0.49** | 35.58 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/gyv8w8h0) |

**E001 mipnerf360/room**

| λ | 全体 B | mask % | offset % | 特徴 % | latent % | **Set** | **ReCo-A** | **Orbit TC** | （ステップ上限、除外） | W&B |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0006 | 4,185,071 | 1.8 | 21.5 | 54.6 | 2.4 | 0.77+0.84 = **1.60** | **-0.19**（16³, M=16） | **0.69** | 1.27 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/f4i2tx7u) |
| 0.001 | 3,323,467 | 1.9 | 21.3 | 53.2 | 2.3 | 0.87+0.83 = **1.70** | **-0.08**（16³, M=16） | **0.77** | 1.18 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lotxl8ib) |
| 0.002 | 2,180,652 | 2.3 | 21.7 | 47.5 | 3.3 | 1.08+0.84 = **1.91** | **-0.19**（16³, M=16） | **0.72** | 1.54 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ealji07x) |
| 0.004 | 1,269,576 | 2.8 | 22.0 | 39.1 | 5.3 | 1.42+0.92 = **2.34** | **-0.50**（16³, M=16） | **0.54** | 3.89 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/q96mi13d) |
| 0.008 | 784,867 | 3.2 | 21.6 | 34.9 | 3.3 | 1.67+0.94 = **2.61** | **-0.63**（16³, M=16） | **0.70** | 12.85 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/s8quu0lh) |

**E004 deep_blending/drjohnson**（参考、判定に使わない）

| λ | 全体 B | mask % | offset % | 特徴 % | latent % | **Set** | **ReCo-A** | **Orbit TC** | （ステップ上限、除外） | W&B |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 3,671,277 | 2.5 | 27.7 | 45.5 | 5.9 | 1.16+1.50 = **2.66** | **0.00**（16³, M=16） | **0.40** | 1.00 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/n8pt33d8) |
| 0.002 | 2,598,511 | 3.0 | 28.7 | 40.0 | 7.6 | 1.44+1.61 = **3.05** | **-0.06**（16³, M=16） | **0.43** | 0.71 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/mwfp86cq) |
| 0.004 | 1,674,219 | 3.7 | 30.2 | 31.2 | 9.5 | 1.84+1.79 = **3.63** | **-0.08**（16³, M=16） | **0.49** | 1.47 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/lf6kux81) |
| 0.008 | 1,042,049 | 4.5 | 30.6 | 21.4 | 12.1 | 2.30+1.94 = **4.24** | **0.06**（16³, M=16） | **0.62** | 3.56 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/h2jrvk0h) |
| 0.016 | 648,849 | 5.3 | 28.8 | 14.7 | 11.9 | 2.70+2.10 = **4.81** | **-0.24**（16³, M=16） | **0.90** | 8.29 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/12rh8ykl) |

**E004 deep_blending/playroom**（参考、判定に使わない）

| λ | 全体 B | mask % | offset % | 特徴 % | latent % | **Set** | **ReCo-A** | **Orbit TC** | （ステップ上限、除外） | W&B |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 2,981,148 | 2.6 | 27.2 | 44.7 | 5.9 | 1.35+1.40 = **2.75** | **-0.16**（16³, M=16） | **0.38** | 0.32 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/duun2sz2) |
| 0.002 | 2,049,944 | 3.2 | 28.4 | 37.3 | 8.2 | 1.68+1.53 = **3.21** | **-0.19**（16³, M=16） | **0.39** | 0.34 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/g0df61tu) |
| 0.004 | 1,360,389 | 3.8 | 28.5 | 30.4 | 9.7 | 2.04+1.61 = **3.64** | **-0.21**（16³, M=16） | **0.47** | 0.70 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/04nwu5a5) |
| 0.008 | 854,265 | 4.5 | 28.6 | 20.7 | 12.6 | 2.49+1.74 = **4.23** | **-0.28**（16³, M=16） | **0.54** | 0.76 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/sp3g743q) |
| 0.016 | 538,463 | 5.3 | 26.3 | 13.7 | 13.2 | 2.89+1.95 = **4.85** | **-0.42**（16³, M=16） | **0.68** | 1.98 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/67wn2zl1) |

### 判定（事前規則：どれかのレート順位で4/8シーン以上が上限 ≥ 5%）

| 案 | j=1（最高レート） | j=2 | j=3 | j=4 | j=5（最低レート） | 判定 |
|---|---|---|---|---|---|---|
| Set | 0/8 | 0/8 | 0/8 | 0/8 | 2/8 | どのレートでも基準に届かない |
| ReCo-A | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | どのレートでも基準に届かない |
| Orbit（TC） | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | どのレートでも基準に届かない |

- Setの上限の最大値：6.34%（drjohnson λ=0.016）
- ReCo-Aの上限の最大値：3.33%（playroom λ=0.008）
- Orbit（TC）の上限の最大値：3.71%（playroom λ=0.008）
<!-- results:end -->
