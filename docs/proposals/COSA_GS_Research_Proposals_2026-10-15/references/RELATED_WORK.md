# 参考文献・新規性監査

**検索・照合基準日：2026-10-15**。本ファイルは3提案に直接関係する主要文献の**選択的レビュー**であって、全世界の関連論文を完全網羅したものではない。査読状態が確認できるものは区別。リンクは一次資料を優先。

| 関連性 | 研究 | 年/ステータス | 主題と提案との差 |
|---|---|---|---|
| 必須基準 | [COSA-GS, Towards Practical Compression of 3D Gaussian Splatting](https://arxiv.org/abs/2609.30245) | 2026/9 preprint | Anchor-wise causal Context + QAT整数推論。全案ベース。[GitHub](https://github.com/pengpeng-yu/COSA-GS)。 |
| Render+Entropy基準 | [HAC++](https://arxiv.org/abs/2501.12255) | TPAMI 2025 | Hash-grid + intra-anchor context、基準比較。[GitHub](https://github.com/YihangChen-ee/HAC-plus)。 |
| Transform衝突 | [SHTC: Sparsity-guided Hierarchical Transform Coding](https://arxiv.org/abs/2505.22908) | 2025 preprint | KLT / residual sparse transform。Orbit単純KLTの新規性を否定。 |
| Gauge量子化衝突 | [GaugeQuant: Online Learning of Quantization-Optimal Bases from LLM Symmetries](https://arxiv.org/abs/2607.20757) | 2026/7 preprint | 等価変換で量子化に最適な基底を探す考え方は既知。 |
| VQ衝突 | [SALVQ: Improving 3D Gaussian Splatting Compression by Scene-Adaptive Lattice Vector Quantization](https://doi.org/10.1109/TIP.2026.3696119) | TIP 2026 | Scene adaptive quantization；Orbitとの比較が必要。 |
| 共有構造衝突・最重要 | [SCION: Scene Composition with Instanced Neural Primitives](https://arxiv.org/abs/2610.02322) | NeurIPS 2026 | 複数Gaussian PrimitiveとInstanceの共有。ReCoで「構造共有が初めて」は不正。[Project](https://princeton-computational-imaging.github.io/SCION/)。 |
| 対称性衝突 | [SymGS: Leveraging Reflective Symmetries for 3DGS Compression](https://ojs.aaai.org/index.php/AAAI/article/view/42449) | AAAI 2026 | 反射的・局所的な対称性による冗長Gaussian省略。ReCo比較対象。 |
| Feature対応衝突 | [CRP-GS: Compressing 3D Gaussian Splatting via Cross-Representation Priors](https://doi.org/10.1109/TIP.2026.3734453) | TIP 2026 | Anchor間のFeature Correspondence / Shared priors。ReCoを単純化すると衝突。 |
| コード負担の低い2D方式 | [KISS-GS](https://fraunhoferhhi.github.io/KISS-GS/) | ECCV 2026 | Prototypeとは異なる画像Codec方式。真の総サイズ基準。 |
| Primitive削減 | [OMG](https://maincold2.github.io/omg/) | NeurIPS 2025 | Primitive compaction + quantization。R–D/FPS強力対照。 |
| Transformer以外の性質 | [Deep Sets](https://arxiv.org/abs/1703.06114) | NeurIPS 2017 | Set invariant/equivariant原理は既知、SetCOSA単純集合Decoderは新規性弱い。 |
| 3D Geometry Coding | [OctAttention](https://arxiv.org/abs/2202.06028) | 2022 | Octree Context entropy coding。SetCOSAがそのまま移植するだけでは弱い。 |
| Progressive | [PCGS](https://ojs.aaai.org/index.php/AAAI/article/view/37304) | AAAI 2026 | Incremental bitstream／rate layers。ReCoのProgressive residualは差別化要。 |
| Rate–Distortion primal | [RDO-Gaussian](https://arxiv.org/abs/2406.01597) | 2024 | Pruning・quantizationをR–D目的で設計。 |
| Structured representation | [Scaffold-GS](https://arxiv.org/abs/2312.00109) | CVPR 2024 | Anchor + K Gaussian offsets。SetCOSAはRenderer Parameterizationを変更。 |

## 論文名や年度の注意

- 2026/10時点で公開から日の浅いSCIONおよびCOSAは追試・第三者評価が増える可能性あり。
- SCIONのNeurIPS採択は公式Projectページに記載。ただし公開GitHubがフル実装を提供するかは別問題。本企画はSCION実装をZIPへコピーしない。
- 「SOTA」は複数のQuality/Size/Speed軸で意味が違う。普遍的な1位を前提としない。
- 上記研究の設計を参照しても、論文本文の再配布、既存モデルコードの再配布を行わない。

## 研究新規性チェックリスト

1. 共有構造ならSCION、SymGS、CRP-GSを読む。
2. 学習可能TransformならSHTC、SALVQ、GaugeQuantを読む。
3. Permutation/SetならDeep Sets、OctAttentionとCOSA Rendering Slot構造を読む。
4. 結果に「初めて」「完全」「常に」「ゼロコスト」という語を使う前に、厳密な定義と反例を示す。
5. トップ会議向けには、数式だけでなく、改善の**必要条件と失敗条件を実験で検証すること**が重要。
