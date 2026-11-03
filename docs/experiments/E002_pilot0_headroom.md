# E002：Pilot 0 — 3案の利得上限（headroom）診断

- 作成：2026-11-02（判定基準は結果を見る前に固定） / 状態：完了（G1判定済み：3案ともno-go）
- コード：[`src/gsclab/probes/pilot0.py`](../../src/gsclab/probes/pilot0.py)
- 実行：`python -m gsclab.probes.pilot0 --run outputs/E001/<dataset>/<scene>/int_lmb<λ>`
- 出力：`outputs/E002/<dataset>/<scene>/int_lmb<λ>/pilot0.json`、W&B group `E002`（job_type `analysis`）

## 目的

学習を伴う実装（Pilot 1）に進む前に、各案が削れるビットの**上限**を、公式int版の実bitstreamとDecoder側の量だけで測る。上限が小さい案はここで止める（DECISION_GATES G1）。

## 測るもの（すべて復号器が持つ量から）

| 対象 | 量 | 意味 |
|---|---|---|
| 共通 | ledger（実バイト）、各streamのモデル予測ビット/実ビット、bits/anchor | どこにビットが使われているか、符号器の非理想分 |
| 共通 | 属性別の量子化歪み予算：復号属性を1つだけ未量子化値へ戻したときのPSNR上昇 | 各streamの量子化がどれだけ画質を失っているか |
| Orbit | 標準化残差（symbol/σ）のGaussian TC [bits/anchor] | 単一の大域回転で取れる因子化ギャップの代理上限 |
| Orbit | チャネル別の歪み寄与 D_j = Σ_i diag(JᵀJ)_ij e_ij²（Hutchinson推定）、その算術/幾何平均比 → 高レート理論でのステップ再配分利得 (C/2)·log2(AM/GM) | per-channel Δ（対角ゲージ）の上限 |
| ReCo | 特徴残差へのk-means平均シフトoracle（M=16/64/256、anchor単位／8³・16³ブロック単位の割当）、index（経験エントロピー）と辞書（fp16）を課金した正味節約 | Prototype条件付き平均（ReCo-A）の上限の目安 |
| Set | H(pattern)−H(K)（slotラベル情報）、Σlog2(K_i!)（順序情報の上界）、slot役割の分離度 | slot-free化で消せる情報の上限 |

## 判定基準（G1、事前固定）

G2の暫定Go基準（同PSNRで実全体レート −5%）に届き得るかを上限で判定する：

- **Orbit**：回転上限（TC × anchors）＋ステップ再配分上限の合計が全体ビットの5%未満 → no-go。
- **ReCo**：k-means oracleの最良正味節約が全体の5%未満 → ReCo-A（平均シフト型）はno-go。※oracleはReCo全体（pose/style/残差codebook）の厳密上限ではないため、「ReCo-Aの上限が小さい」と記録し、反復構造の量（ブロック統計）と併せて判断する。
- **Set**：ラベル情報＋順序上界の合計が全体の5%未満 → no-go。上界が5%以上でも達成可能性は示さないので、Pilot 1のslot-free描画パリティ試験（同数Gaussianで蒸留しPSNR/FPS比較）を次の関門にする。
- 3シーン（playroom, bicycle, garden 以上）で判定し、シーン間で結論が割れた場合はシーン別に記録する。

## 結果

<!-- results:start -->
### G1集計（`python -m gsclab.analysis.pilot0_summary` が自動生成。値は全体ビットに対する上限%）

| dataset | scene | run | 全体 B | anchors | latent % | Orbit 回転+ステップ | ReCo-A 最良 | Set ラベル+順序 | 空間文脈（探索） | W&B |
|---|---|---|---|---|---|---|---|---|---|---|
| deep_blending | drjohnson | E001/int_lmb0.004 | 1,750,595 | 110,847 | 4.2 | 0.82+1.63 = **2.45** | **0.09**（8³, M=16） | 1.86+1.74 = **3.60** | 0.29 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8wqa4hcu) |
| deep_blending | playroom | E001/int_lmb0.004 | 1,567,792 | 81,074 | 0.0 | 2.77+0.48 = **3.25** | **2.13**（8³, M=64） | 1.72+1.35 = **3.06** | 1.39 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/28q610o0) |
| mipnerf360 | bicycle | E001/int_lmb0.002 | 4,150,854 | 255,949 | 4.0 | 0.72+0.51 = **1.23** | **-0.30**（16³, M=16） | 1.50+0.46 = **1.96** | 0.17 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/j9bf3r2m) |
| mipnerf360 | garden | E001/int_lmb0.002 | 4,632,598 | 220,429 | 2.5 | 0.45+0.37 = **0.82** | **-0.37**（16³, M=16） | 2.05+0.56 = **2.62** | 0.11 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/zv88dhqd) |
| mipnerf360 | room | E001/int_lmb0.002 | 2,180,652 | 108,908 | 3.3 | 0.72+1.54 = **2.26** | **-0.19**（16³, M=16） | 1.08+0.84 = **1.91** | 0.35 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/ihjlceap) |

判定（事前固定の規則：上限 < 5% → no-go）：
- **Orbit**：drjohnson no-go, playroom no-go, bicycle no-go, garden no-go, room no-go
- **ReCo-A**：drjohnson no-go, playroom no-go, bicycle no-go, garden no-go, room no-go
- **Set**：drjohnson no-go, playroom no-go, bicycle no-go, garden no-go, room no-go

#### 参考：G1対象外のrun（事前登録の母集団＝E001の公式int版ではない。判定には使わない）

| dataset | scene | run | 全体 B | anchors | latent % | Orbit 回転+ステップ | ReCo-A 最良 | Set ラベル+順序 | 空間文脈（探索） | W&B |
|---|---|---|---|---|---|---|---|---|---|---|
| deep_blending | playroom | E003/int_lmb0.004_qat5k | 1,370,704 | 86,968 | 9.5 | 0.49+7.89 = **8.38** | **-0.13**（16³, M=16） | 2.06+1.65 = **3.72** | -0.07 | [run](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9mumt11e) |
<!-- results:end -->

### deep_blending/playroom、int λ=0.004（[W&B](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/28q610o0)、`outputs/E002/deep_blending/playroom/int_lmb0.004/pilot0.json`）

全体 1,567,792 B、81,074 anchors。全streamで実長/モデル予測ビット = 0.9998〜1.0005（rANSはほぼ理想的。改善余地は確率モデル側にしかない）。

| 量 | 値 | 全体に対する上限 |
|---|---|---|
| 量子化の画質損失（全属性を未量子化へ） | +0.229 dB（特徴 +0.171、offset +0.035、位置スケール +0.015、Gaussスケール +0.007） | — |
| **Orbit** 標準化残差のTC | 4.29 bits/anchor（特徴streamは73.1 bits/anchor） | 2.77% |
| **Orbit** ステップ再配分（高レート理論） | 0.74 bits/anchor、チャネル別歪み寄与 max/min 2.87、AM/GM 1.032 | 0.48% |
| **ReCo-A** k-means平均シフトoracle（index・辞書課金後） | 最良は8³ブロック・M=64で33.4 kB | 2.13% |
| **Set** slotラベル情報 H(pattern)−H(K) | 4.88 − 2.23 = 2.65 bits/anchor | 1.72% |
| **Set** 順序情報の上界 Σlog2(K!) | offset streamの5.36% | 1.35% |

補足：
- 特徴の予測σの中央値は1.11 symbol、σ>2のシンボルは0%（低レート域）。高レート理論のステップ再配分上限はこの領域では過大評価側の目安。歪み寄与は一様量子化モデルとほぼ一致（実測/一様 0.96〜1.06）し、チャネル間でほぼ均等。
- anchorは疎で、ブロックあたり平均1.1（4³）〜4.3（32³）個。
- K（有効offset数）の分布：1〜5に集中（平均2.48、6以上は283個）。slotの使用率は極端に偏る（slot 0・8はほぼ不使用、slot 5は71.8%）が、slot平均位置の分離はslot内ばらつきの0.27倍で、位置で役割が分かれているわけではない。
- anchor latentは不使用（E001の観察参照）。

探索的診断（G1の対象外、提案3案とは別の仮説候補）：
- **2パス空間文脈**（偶数Morton番号を先に復号し、奇数アンカーを最近傍の偶数アンカー k 個の標準化残差・復号済み特徴から線形予測。予測器は奇数集合の半分で学習、残り半分で評価、fp16重みを課金）：k=4〜8でチャネル別R²平均0.195（最大0.32）、奇数アンカーの特徴ビット −7.0%、正味で全体の −1.39%。全アンカーに効く多パス化でも全体の3%前後が目安。COSAが設計上捨てている空間文脈の価値はこの程度。

### deep_blending/drjohnson、int λ=0.004（追加シーン、[W&B](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/8wqa4hcu)）

全体 1,750,595 B、110,847 anchors、復号後PSNR 29.553 dB。rANSの実長/モデル予測ビットは0.9999〜1.0011。

| 量 | 値 | 全体に対する上限 |
|---|---|---|
| 量子化の画質損失（全属性を未量子化へ） | +0.177 dB（特徴 +0.103、Gaussスケール +0.032、offset +0.031、位置スケール +0.007） | — |
| **Orbit** 標準化残差のTC | 1.03 bits/anchor（特徴streamは45.3 bits/anchor） | 0.82% |
| **Orbit** ステップ再配分（高レート理論） | 2.06 bits/anchor、チャネル別歪み寄与 max/min 6.09、AM/GM 1.093 | 1.63% |
| **ReCo-A** k-means平均シフトoracle | 最良は8³ブロック・M=16で1.6 kB | 0.09% |
| **Set** slotラベル情報 H(pattern)−H(K) | 4.65 − 2.30 = 2.35 bits/anchor | 1.86% |
| **Set** 順序情報の上界 Σlog2(K!) | offset streamの5.82% | 1.74% |

補足：
- **latentは部分的に崩壊**：4チャネル中0・1は生きていて（31.4 kB + 41.4 kB、全体の4.2%）、2・3は全シンボル0（36 B）。
- latentが生きているこのシーンでは、特徴の標準化残差のTC（1.03 vs playroomの4.29 bits/anchor）とk-means oracle（0.09% vs 2.13%）、2パス空間文脈（k=8で正味0.29% vs 1.39%、R²平均0.051 vs 0.195）がいずれもplayroomより大幅に小さい。latentが特徴間の相関と近傍との冗長性の一部を吸収していると考えられ、崩壊したplayroomでの上限は文脈系の案に対して過大評価側だったことと整合する。
- 特徴の予測σの中央値0.64 symbol、σ>2は1.0%、ゼロシンボル61%（playroomより低レート寄り）。チャネル1が歪み寄与の最大（他チャネルの2〜5倍）で、ステップ再配分の上限はplayroomより大きいが、それでも1.6%。
- K分布 [0, 41720, 21333, 19260, 15209, 9137, 4186, 2, 0, 0, 0]（平均2.47）。slot 0・4・8・9はほぼ不使用、slot 5が78%。slot平均位置の分離はslot内ばらつきの0.34倍。

### mipnerf360/bicycle、int λ=0.002（G1必須シーン、[W&B](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/j9bf3r2m)、`outputs/E002/mipnerf360/bicycle/int_lmb0.002/pilot0.json`）

全体 4,150,854 B、255,949 anchors、復号後PSNR 24.733 dB（テスト25視点）。rANSの実長/モデル予測ビットは0.9998〜1.0004（ほぼ全シンボル0のlatentチャネル2・3を除く）。

| 量 | 値 | 全体に対する上限 |
|---|---|---|
| 量子化の画質損失（全属性を未量子化へ） | +0.107 dB（特徴 +0.066、Gaussスケール +0.023、offset +0.011、位置スケール +0.005） | — |
| **Orbit** 標準化残差のTC | 0.94 bits/anchor（特徴streamは61.2 bits/anchor） | 0.72% |
| **Orbit** ステップ再配分（高レート理論） | 0.66 bits/anchor、チャネル別歪み寄与 max/min 2.58、AM/GM 1.029 | 0.51% |
| **ReCo-A** k-means平均シフトoracle | 全設定で正味は負（最良は16³ブロック・M=16） | −0.30% |
| **Set** slotラベル情報 H(pattern)−H(K) | 3.31 − 1.36 = 1.94 bits/anchor | 1.50% |
| **Set** 順序情報の上界 Σlog2(K!) | offset streamの2.32% | 0.46% |

補足：
- latentは学習途中で一時崩壊し12Kで回復（E003の追記）。最終的にチャネル0・1が生きていて（78.0 kB + 85.9 kB、全体の3.95%）、2・3はほぼ全シンボル0。
- 特徴の予測σの中央値1.18 symbol、σ>2は32.9%、ゼロシンボル52%（deep_blendingの2シーンより高レート寄り）。特徴streamが全体の47.2%、offsetが20.0%。
- anchorは疎で、ブロックあたり平均1.06（4³）〜1.90（32³）個。k-means oracleはどのブロック・Mでも索引のコストが特徴ビットの減少を上回る。
- K分布 [0, 165468, 58234, 26742, 4894, 565, 41, 5, 0, 0, 0]（平均1.50）。slot 5が75%、slot 3が36%、他は17%以下。slot平均位置の分離はslot内ばらつきの0.13倍。
- 探索的診断：2パス空間文脈はk=8で正味 −0.17%（R²平均0.035）。異属性文脈は線形予測で正味最大0.20%。チャネル別ステップの実測（追加分析4と同じ方法）はα=0.25で −0.46%、0.5で +1.24%、1.0で +1.61%（単一ステップ比のBD-rate）。感度の裾はplayroom `qat5k`より軽い（上位20 anchorの占める割合 中央値8.9%）。
- 特徴ステップを一様に変えたときの傾き（model bits、indexを付け替えた推定）：β=0.9で +2.69%・+0.011 dB、β=1.12で −2.87%・−0.014 dB（0.1 dBあたり20〜25%）。論文float曲線のこの付近の傾き（0.1 dBあたり12〜17%）より高く、playroom `qat5k`（約6.5%）とは逆向き。実bitstreamでの検証はE005で行う（この観察で基準は変えない）。

### G1の判定（2026-11-03 09:05、garden・roomの結果が揃った時点）

- **3案ともno-go**（事前規則：上限 < 5%）。必須3シーン（playroom・bicycle・garden）と追加2シーン（drjohnson・room）のすべてで、3案の上限が5%未満だった。最大はSetのdrjohnson 3.60%、Orbitのplayroom 3.25%、ReCo-Aのplayroom 2.13%（latentが崩壊したモデル）。
- garden（λ=0.002、4,632,598 B、220,429 anchors）：Orbit 0.82%、ReCo-A −0.37%、Set 2.62%。room（λ=0.002、2,180,652 B、108,908 anchors）：Orbit 2.26%、ReCo-A −0.19%、Set 1.91%。
- Orbitのステップ上限の再現性の注記（追加分析3）は判定に影響しない（どのシーンでも5%未満）。
- G1後の扱い：3案は「測った仕組み」についてno-goと記録し、中心的な発想のうちG1で測っていない部分を[研究計画 §4b（Phase 1R）](../RESEARCH_PLAN.md)で再定式化して測る（E006〜E009）。

### 追加分析（事後・探索的、G1の判定には使わない。2026-11-02 22:00、bicycle・gardenの結果を見る前に記録）

E003で、E001の公式int版はlatentが崩壊（playroom）または部分崩壊（drjohnson）していることが分かった。G1の母集団は事前登録どおりE001の公式int版のままとし、別途latentが健全なモデル（E003 `qat5k`、playroom λ=0.004）でPilot 0を実行した（[W&B](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9mumt11e)、上の「参考」表）。

1. **健全なモデルでは文脈系の余地がさらに小さい**：標準化残差のTC 0.61 bits/anchor（全体の0.49%）、ReCo-A −0.13%、2パス空間文脈 −0.07%、Set 3.72%。
2. **異属性文脈（新規の探索）**：offset・Gaussスケールを復号済み特徴で条件付ける順序、特徴を復号済みoffset・スケールで条件付ける順序のどちらも、線形予測で全体の0.02%以下（小MLPは過学習で負）。COSAが属性間の条件付けを持たないことによる損失は無視できる。
3. **Orbitの「ステップ再配分」上限（高レート理論）は再現性がない**：同じcheckpointで7.89%と22.66%（AM/GM 1.54と3.45）。原因を調べた：
   - 描画感度（Hutchinson、diag(JᵀJ)）は裾が重い。各チャネルの合計のうち中央値で63〜67%（最大98%）を、約8.7万anchor中の上位20 anchorが占める。
   - その少数anchorでは、rasterizerのbackwardが非決定的（同一入力の2回のbackwardで最大勾配が22.8と30.7、他のanchorは相対1e-4で一致。forwardは完全一致）。
   - よってチャネル別の歪み寄与とAM/GMは外れ値の数値誤差に支配される。分散が大きいほどAM/GMは大きく出るので、G1表のステップ上限は過大側に偏る。
4. **ステップ再配分を実測した**（学習なし。特徴をチャネル別ステップ Δ·β·c_j, c_j ∝ s_j^(−α/2)（s_jは各anchorの値をチャネル内99.9%点で打ち切った感度）で再量子化し、同じ確率モデルで符号化し直して描画。αごとにβを振ってRD曲線を作り、単一ステップ（α=0）とBD-rate比較）：α=0.25で +0.21%、0.5で +0.98%、1.0で +0.57%（打ち切りなしの感度では +0.55%、+2.8%、+6.0%）。**チャネル別ステップは利得を生まない**。
5. 属性間のステップ配分（[`gsclab.probes.posthoc`](../../src/gsclab/probes/posthoc.py)、`outputs/E002/deep_blending/playroom/int_lmb0.004_qat5k/posthoc.json`）：特徴・offset・Gaussスケールのステップを個別に±10〜25%動かした局所的なRD傾きは属性間でほぼ揃っており、配分を変えて得られるのは同PSNRで0.6%未満。 一方、どの属性のステップを細かくしても、λを変えて学習し直したRD曲線（論文float、playroom付近で 0.1 dBあたり約18%）より少ないレート増でPSNRが上がる（特徴：0.1 dBあたり約6.5%、Gaussスケール：約3%）。学習の歪み項がL1+D-SSIMでPSNR（MSE）と異なるためと考えられ、符号化時にPSNR向けにステップを細かくすれば同PSNRで数%得られる可能性があるが、SSIM・LPIPSとのトレードオフになり得るので提案3案とは別の論点として扱う（未検証）。（2026-11-03：[E005](E005_encode_time_steps.md)で実bitstream・3指標・4 runで検証した。一般的な利得ではなく、playroomだけのPSNR上の効果で、そこでもLPIPSではλ曲線より悪い）
6. **anchor単位の事後枝刈り**（同じ`posthoc`、同じ出力）：各anchorの寄与を学習視点（1/4間引き）でのαブレンディング重みの総和（LightGaussianの重要度と同じ量。色に加えたanchorごとのバイアスに対する描画和の勾配として厳密に計算）で測り、重み/ビット の小さい順に除いてテスト視点で評価した。COSAの文脈はanchor単位なので、残りのanchorの符号長は変わらない（octreeは平均で按分）。2%除去で −1.89%・−0.038 dB、5%で −4.64%・−0.171 dB（ランダム除去は2%で −0.111 dB）。0.1 dBあたり約5%のレート削減で、λ曲線（約18%）よりはるかに非効率。寄与0のanchorは398個（0.46%）だけ。**学習後のanchor集合はRD的に無駄が少ない**。（一次近似の「除去の影響」（不透明度倍率の勾配）で順位付けすると、停留点では勾配の符号がほぼ雑音なのでランダムより悪かった：2%除去で −1.86 dB。）

G1への影響：Orbitの判定量（回転TC＋ステップ上限）は事前登録どおり計算・報告するが、ステップ上限は上記3の理由で再現性がないため、bicycle・gardenで5%を超えた場合もその数値だけでは利得の存在を示さない（規則上は「no-goではない」となりPilot 1へ進む。その場合のPilot 1はチャネル別ステップの学習で、上記4の実測がその前段の証拠になる）。
