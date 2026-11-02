# E002：Pilot 0 — 3案の利得上限（headroom）診断

- 作成：2026-11-02（判定基準は結果を見る前に固定） / 状態：1/3シーン完了（playroom）、bicycle・garden待ち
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

暫定：3案とも上限が5%未満。G1の判定はbicycle・gardenの結果が揃ってから行う（事前の規則通り）。
