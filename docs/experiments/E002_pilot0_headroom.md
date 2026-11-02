# E002：Pilot 0 — 3案の利得上限（headroom）診断

- 作成：2026-11-02（判定基準は結果を見る前に固定） / 状態：コード実装済み、E001 checkpoint待ち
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

（未実施）
