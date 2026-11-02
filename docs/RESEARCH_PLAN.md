# 研究計画：COSA-GSを基盤とした3DGS圧縮の新手法検証

最終更新：2026-11-02 / 状態：Phase 0（基盤構築・ベースライン再現）実行中

入力資料：
- 研究動向：[3dgs_compression_literature_review.md](3dgs_compression_literature_review.md)（2026-10-21時点、約170本）
- 提案パッケージ：[proposals/COSA_GS_Research_Proposals_2026-10-15/](proposals/COSA_GS_Research_Proposals_2026-10-15/)（読み取り専用。Orbit-GS / ReCo-GS / SetCOSA の3案）
- 先行プロジェクト `/workspace/D-HAC++`（2026-08〜10、同一マシン）の実測知見（下記「先行知見」）

## 1. 目的と成功の定義

COSA-GS（arXiv 2609.30245、公式実装 commit `d81f98a`）を基盤に、提案3案の仮説を**実bitstream（`len(scene.bin)`）でのR–D改善**という基準で検証し、生き残った1案へ資源を集中する。

- **主指標**：PSNR（8bit量子化した描画、COSAの`evaluate`と同一）対 実バイト数、シーン別BD-rate（共通PSNR区間のみ積分）の平均±分散。
- **成功**：COSA公式（int版）と、同じ追加学習予算を与えたCOSA（extra-steps）の両方に対し、複数シーン・複数レートでPareto改善。復号時間・FPSの悪化は併記。
- **撤退**：各案の`experiments/DECISION_GATES.md`のゲートに従う。予め決めた閾値を結果を見た後で動かさない。

## 2. コード監査で確認した基準仕様（提案資料の記述を実コードで検証）

| 項目 | 実装上の事実（`third_party/COSA-GS`） | 研究上の意味 |
|---|---|---|
| 量子化ステップ | 属性ごとに**スカラー1個**（`log_{feat,offset,position_scaling,gaussian_scaling,anchor_latent}_coding_scale`）。特徴32chは共通ステップ | Orbitの「per-channel Δ」はCOSAに無い自由度。ただし対角ゲージ（チャネル拡縮をMLP第1層へfold）でも同じ効果が0 byteで得られる点に注意 |
| 確率モデル | 文脈からmean＋scale index（128段、0.1〜256の対数格子）を予測する因子化離散Gaussian。特徴チャネル間の自己回帰なし | Orbitの回転の利得源は因子化ギャップ（TC）のみ |
| 文脈 | 量子化座標→`anchor_coord_encoder`、4chのanchor latentを段階的ARで符号化し融合 | ReCoのPrototypeはこの24ch文脈と競合 |
| Offset | slotごと（K=10）の平均・scaleを予測、active slotのみ符号化。mask は 2^K パターンの共有CDF（1023境界×2B=2046B） | SetCOSAの対象。slot固定の出力ヘッドとslot順は1対1対応 |
| 重み | float版：符号化対象パラメータを全てFP16。int版：エントロピー網をint8 QAT（重み・活性8bit、int32累積、固定小数点20bit）、描画MLPはFP16 | Orbitのfold後重みはFP16丸めを受ける |
| 学習 | Scaffold-GS 15K → RD 30K（Mip360）。mask確定25K、QAT observer凍結25K、5K毎にcompress→decompress→評価 | 全手法で同一のScaffold初期値（E000）を共有 |

## 3. 先行知見（`/workspace/D-HAC++`、同一マシン・同一COSA commit）

1. **事後self-gauge（Orbit-GSの事後版に相当）はno-go**：Playroom λ=0.004で、学習済み表現を固定したまま有界SVDゲージ（=回転＋チャネル拡縮）を実rANS長で最適化。特徴stream −7.6〜−11.7%（全体 −2.5〜−3.8%）だがPSNRが−0.04〜−0.21 dB低下し、同じ画質低下ならRD曲線上を動く方が得だった（`outputs/cosags/self_gauge/bounded-svd_lambda_0.004/discovery_summary.json`, decision=`no_go`）。
   → Orbitで未検証なのは**ゲージを含めた同時RD学習**のみ。「COSA＋extra steps」「COSA＋per-channel Δ」を必須対照にする。
2. ゲージ自由度の実在：特徴空間の固有値スペクトルはシーン間で一致（0.981）するが軸は無相関（−0.001）＝特徴座標は任意。シーン内残差構造は小さい（HAC++でR² 0.017–0.073）。
3. COSA float版の再現（bicycle/drjohnson/playroom）とCOSA論文のper-scene公表値（Tables 11–13）が記録済み → `configs/reference/cosa_paper_results.json` に取り込み済み。
4. int版（QAT整数推論）はこのマシンで未検証だった → 本プロジェクトでsm_120用ビルドを解決（[ENVIRONMENT.md](ENVIRONMENT.md)）。

## 4. 3案の位置付け（実験前の評価）

| 案 | 狙う冗長性 | 利得の上限を決める量（Pilot 0で測る） | 主なリスク |
|---|---|---|---|
| **Orbit-GS** | 量子化座標の選択（回転＋チャネル別ステップ） | 条件付き残差のTC（回転）、チャネル別描画感度の算術/幾何平均比（ステップ配分）、学習済み点でのゲージ方向のRD勾配 | 収束点ではゲージ方向の勾配が0になりうる（同時学習が既に最適）。事後版は既にno-go |
| **ReCo-GS** | シーン内の反復構造 | Encoder-only oracle（最良プロトタイプ／近傍）による残差エントロピー削減 − index・辞書コスト | SCION（NeurIPS 2026）と衝突。自然シーンで反復が乏しい。4ch latentと重複 |
| **SetCOSA** | slotラベル（順序）と固定Kの冗長性 | mask stream実長、H(pattern)−H(K)、offset bitsに対するlog2(K!)上界、slot役割の偏り | slot固有ヘッドの表現力喪失、Octree overhead（K≤10）、FPS低下 |

初期優先度は決めない。Pilot 0の上限診断で、上限自体が全体の数%未満の案は早期に棄却する（ゲートG1）。

## 5. フェーズと現在地

| Phase | 内容 | 実験ID | 状態 |
|---|---|---|---|
| 0 | 環境構築、Scaffold-GS 15K（全13シーン）、COSA-GS int版 5レート×13シーン | E000, E001 | **実行中** |
| 0.5 | Pilot 0診断：各案の利得上限（実bitstream ledger＋確率モデル＋描画感度） | E002 | 準備中（E001の最初のcheckpoint待ち） |
| 1 | G1を通過した案のfloat版最小実装：1 scene × 2 rates、COSA extra-steps対照 | E1xx | 未着手 |
| 2 | int版移植、2 scenes × 3 rates、entropy復号シンボルのビット一致検査 | E2xx | 未着手 |
| 3 | 全9+2+2シーン × 5レート × 2 seeds、BD-rate、復号時間（単独GPUで再計測） | E3xx | 未着手 |

ゲートの判定規則は提案資料 [`experiments/DECISION_GATES.md`](proposals/COSA_GS_Research_Proposals_2026-10-15/experiments/DECISION_GATES.md) を採用し、暫定Go基準「同PSNRで実全体レート −5% 以上」を変更しない。

## 6. ベースライン再現の基準（E001）

- 公式int版 `scaffold_codec_int.train`、設定は公式`config/codec30k_*.yaml`のまま（変更はデータ/出力パスとλのみ）。
- 比較値：COSA論文 Tables 11–13（float版の主設定）。int版は論文でfloat版とほぼ同等とされるため、シーン平均でPSNR ±0.1 dB・サイズ ±5% 程度を「再現」の目安とする（目安であり、外れた場合は原因を調べて記録する）。
- 計時（train/encode/decode秒）はキュー実行中の値であり、論文比較用の復号時間はPhase 3で単独実行して再計測する。

## 7. 評価・記録の規約（全実験共通）

- バイト数は`scene.bin`の実長。`gsclab.bitstream.ledger`で全バイトを成分に割り当て、合計が実長と一致することをassert（提案資料PROTOCOL §5のbit ledger）。
- `MB = 10^6 bytes`、`MiB = 2^20 bytes`を区別。
- 圧縮前PSNRと復号後PSNRを混同しない（COSAの`evaluate`は常に復号後モデルで描画）。
- Encoder-only情報（教師特徴、未復号値）を確率予測へ流さない。Decoderが持たない情報はside infoとして課金。
- 全runはW&B（project `3dgs-compression`、group=実験ID）と`docs/experiments/runs.jsonl`に記録し、実験ノート（`docs/experiments/E*.md`）からリンクする。
