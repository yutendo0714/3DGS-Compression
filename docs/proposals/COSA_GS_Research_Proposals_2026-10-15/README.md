# COSA-GSを基盤とした3つの次世代3DGS圧縮モデル：研究設計パッケージ

**調査・設計基準日：2026-10-15**  
**言語：日本語**  
**位置付け：理論・実装・検証計画を含む研究プロポーザル（性能の実測報告ではない）**

## 最初に読む順序

1. [`00_EXECUTIVE_DECISION.md`](00_EXECUTIVE_DECISION.md) — 3案の結論、学術的新規性監査、実装優先順位
2. [`01_COSA_CODE_AUDIT.md`](01_COSA_CODE_AUDIT.md) — COSA-GSの原論文と公開実装に対応するコード経路
3. [`02_MATH_THEOREMS_AND_COUNTEREXAMPLES.md`](02_MATH_THEOREMS_AND_COUNTEREXAMPLES.md) — 数学的成立条件と否定的な反例
4. [`03_CROSS_TASK_IDEAS.md`](03_CROSS_TASK_IDEAS.md) — 他タスクから持ち込む原理と境界
5. [`designs/ORBIT_GS.md`](designs/ORBIT_GS.md) — **量子化最適Gauge / Render-aware Orbit Coding**
6. [`designs/RECO_GS.md`](designs/RECO_GS.md) — **幾何・外観の共有構造 + Residual Instancing**
7. [`designs/SET_COSA.md`](designs/SET_COSA.md) — **Slot-free / Hybrid Gaussian Set Codec**
8. [`implementation/CODE_PATCH_BLUEPRINT.md`](implementation/CODE_PATCH_BLUEPRINT.md) — 変更関数・データ構造・ストリーム仕様
9. [`experiments/PROTOCOL.md`](experiments/PROTOCOL.md) — 再現・アブレーション・統計・失敗判定
10. [`experiments/DECISION_GATES.md`](experiments/DECISION_GATES.md) — 仮説を棄却する段階基準
11. [`references/RELATED_WORK.md`](references/RELATED_WORK.md) — 先行研究と差分、再確認事項
12. [`probes/README.md`](probes/README.md) — 小規模な数学検証スクリプトとデータ診断コード

## 成果物の範囲

- 原論文と公開GitHubコードに基づく既存アーキテクチャの根拠の整理
- 3案それぞれの**提案モデル定義、厳密なEncoder/Decoder依存、損失関数、サイド情報コスト、破綻リスク**
- 研究フェーズと実験・対照群・継続/撤退の判断基準
- 単独実行可能な軽量プローブ：Gaugeの等価性テスト、PrototypeのMDL閾値、Permutation依存の検証、圧縮コスト監査
- 出典一覧と先行研究との新規性衝突の明示

### 含まれないもの（重要）

**実験済みの性能値、COSA-GS自体のソースコード、COSA-GSへ適用済みの完成パッチ、学習済み重み、フルCodecの動作保証は含まない。** 同梱のPythonコードは数学的不変性や符号量評価ロジックの小規模な検証用であり、圧縮研究の実機ベンチマークではない。元リポジトリの許諾に依存しないよう独自コードのみ同梱。

## 先行研究との重要な衝突

- **SCION (NeurIPS 2026)**：Gaussian群を共有PrimitiveとInstanceへ分解する。したがって「3D Scene Grammar」一般は新規性として主張できない。ReCo-GSは**高忠実度Residual Coding / 直接モード / 全符号長MDL**で差別化しなければならない。
- **SHTC (2025 preprint)**：Transform Codingを3DGSに導入。したがって「COSAにKLTを足す」は弱い。Orbit-GSは**MLP-Feature等価な変換と、その等価類の中での量子化・符号長・描画感度の共同最適化**が主張の中心。
- **GaugeQuant (2026 preprint)**：Gauge symmetryで量子化しやすい表現を選ぶ発想は既にある。3DGS独自の描画関数とRate–Distortion–Complexityを実証する必要がある。
- **SymGS (AAAI 2026) / CRP-GS (TIP 2026)**：幾何対称性・Anchor対応の情報共有は既に研究済み。
- **Deep Sets / 点群Octree Codec**：Permutation不変集合・Occupancy符号化自体は新規でない。SetCOSAは**Slot-free Scaffold Renderer と低コストの適応的集合符号化の共同設計**を実証する必要がある。

## 再現性と数値表記

- COSA-GSの公表値は資料内で**「原論文報告」**と記載し、提案モデルの予想値とは区別。
- `MB = 10^6 bytes`、`MiB = 2^20 bytes`を厳密に区別。原論文のMip-NeRF360 15K+30K実験における 27.61 dB / **4.20 MiB** は比較基準の一例。
- ビットレートは必ずモデル重み・CDF・Geometry・Codebook・Index・Side informationまで含む `.bin` の実バイト長で評価。
- 固定符号化順序はエンコーダとデコーダで一致し、量子化後の復号済み情報からのみ予測分布を計算する。
- 研究の新規性・採択可能性・改善量は**仮説**であり、未検証。

## 動作確認

```bash
cd COSA_GS_Research_Proposals_2026-10-15
python -m unittest discover -s tests -v
python probes/sanity_probes.py --help
```

NumPyがあれば動作。Python 3.10+を想定。COSA-GSのPyTorch/CUDA依存とは独立。
