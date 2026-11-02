# E002：Pilot 0 — 3案の利得上限（headroom）診断

- 作成：2026-11-02（判定基準は結果を見る前に固定） / 状態：必須3シーン中1シーン（playroom）＋追加1シーン（drjohnson）完了、bicycle・garden待ち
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

判定（事前固定の規則：上限 < 5% → no-go）：
- **Orbit**：drjohnson no-go, playroom no-go
- **ReCo-A**：drjohnson no-go, playroom no-go
- **Set**：drjohnson no-go, playroom no-go
- G1の必須シーンのうち未完了：bicycle, garden（揃うまで最終判定はしない）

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

暫定：2シーンとも3案の上限が5%未満。G1の判定はbicycle・gardenの結果が揃ってから行う（事前の規則通り）。

### 追加分析（事後・探索的、G1の判定には使わない。2026-11-02 22:00、bicycle・gardenの結果を見る前に記録）

E003で、E001の公式int版はlatentが崩壊（playroom）または部分崩壊（drjohnson）していることが分かった。G1の母集団は事前登録どおりE001の公式int版のままとし、別途latentが健全なモデル（E003 `qat5k`、playroom λ=0.004）でPilot 0を実行した（[W&B](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/3dgs-compression-cosa/runs/9mumt11e)、上の「参考」表）。

1. **健全なモデルでは文脈系の余地がさらに小さい**：標準化残差のTC 0.61 bits/anchor（全体の0.49%）、ReCo-A −0.13%、2パス空間文脈 −0.07%、Set 3.72%。
2. **異属性文脈（新規の探索）**：offset・Gaussスケールを復号済み特徴で条件付ける順序、特徴を復号済みoffset・スケールで条件付ける順序のどちらも、線形予測で全体の0.02%以下（小MLPは過学習で負）。COSAが属性間の条件付けを持たないことによる損失は無視できる。
3. **Orbitの「ステップ再配分」上限（高レート理論）は再現性がない**：同じcheckpointで7.89%と22.66%（AM/GM 1.54と3.45）。原因を調べた：
   - 描画感度（Hutchinson、diag(JᵀJ)）は裾が重い。各チャネルの合計のうち中央値で63〜67%（最大98%）を、約8.7万anchor中の上位20 anchorが占める。
   - その少数anchorでは、rasterizerのbackwardが非決定的（同一入力の2回のbackwardで最大勾配が22.8と30.7、他のanchorは相対1e-4で一致。forwardは完全一致）。
   - よってチャネル別の歪み寄与とAM/GMは外れ値の数値誤差に支配される。分散が大きいほどAM/GMは大きく出るので、G1表のステップ上限は過大側に偏る。
4. **ステップ再配分を実測した**（学習なし。特徴をチャネル別ステップ Δ·β·c_j, c_j ∝ s_j^(−α/2)（s_jは各anchorの値をチャネル内99.9%点で打ち切った感度）で再量子化し、同じ確率モデルで符号化し直して描画。αごとにβを振ってRD曲線を作り、単一ステップ（α=0）とBD-rate比較）：α=0.25で +0.21%、0.5で +0.98%、1.0で +0.57%（打ち切りなしの感度では +0.55%、+2.8%、+6.0%）。**チャネル別ステップは利得を生まない**。
5. 属性間のステップ配分（[`gsclab.probes.posthoc`](../../src/gsclab/probes/posthoc.py)、`outputs/E002/deep_blending/playroom/int_lmb0.004_qat5k/posthoc.json`）：特徴・offset・Gaussスケールのステップを個別に±10〜25%動かした局所的なRD傾きは属性間でほぼ揃っており、配分を変えて得られるのは同PSNRで0.6%未満。 一方、どの属性のステップを細かくしても、λを変えて学習し直したRD曲線（論文float、playroom付近で 0.1 dBあたり約18%）より少ないレート増でPSNRが上がる（特徴：0.1 dBあたり約6.5%、Gaussスケール：約3%）。学習の歪み項がL1+D-SSIMでPSNR（MSE）と異なるためと考えられ、符号化時にPSNR向けにステップを細かくすれば同PSNRで数%得られる可能性があるが、SSIM・LPIPSとのトレードオフになり得るので提案3案とは別の論点として扱う（未検証）。
6. **anchor単位の事後枝刈り**（同じ`posthoc`、同じ出力）：各anchorの寄与を学習視点（1/4間引き）でのαブレンディング重みの総和（LightGaussianの重要度と同じ量。色に加えたanchorごとのバイアスに対する描画和の勾配として厳密に計算）で測り、重み/ビット の小さい順に除いてテスト視点で評価した。COSAの文脈はanchor単位なので、残りのanchorの符号長は変わらない（octreeは平均で按分）。2%除去で −1.89%・−0.038 dB、5%で −4.64%・−0.171 dB（ランダム除去は2%で −0.111 dB）。0.1 dBあたり約5%のレート削減で、λ曲線（約18%）よりはるかに非効率。寄与0のanchorは398個（0.46%）だけ。**学習後のanchor集合はRD的に無駄が少ない**。（一次近似の「除去の影響」（不透明度倍率の勾配）で順位付けすると、停留点では勾配の符号がほぼ雑音なのでランダムより悪かった：2%除去で −1.86 dB。）

G1への影響：Orbitの判定量（回転TC＋ステップ上限）は事前登録どおり計算・報告するが、ステップ上限は上記3の理由で再現性がないため、bicycle・gardenで5%を超えた場合もその数値だけでは利得の存在を示さない（規則上は「no-goではない」となりPilot 1へ進む。その場合のPilot 1はチャネル別ステップの学習で、上記4の実測がその前段の証拠になる）。
