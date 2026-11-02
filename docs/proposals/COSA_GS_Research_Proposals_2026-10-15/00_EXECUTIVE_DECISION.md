# Executive Decision：3案をどこまで詰めるべきか

## 結論を先に

**現段階で「3案すべて理論・実装・先行研究・実験を含めて完成した圧縮手法」とは言えない。** 原理が破綻する条件を限定した研究仕様へ仕上げたが、真の学術的新規性とR–D改善は実際のBitstreamの比較以外では確定しない。

| 優先軸 | 第一候補 | 判断 |
|---|---|---|
| 全体R–Dの大幅改善に最も賭ける | **ReCo-GS** | 空間的な反復構造を複数Anchor単位で予測し、冗長なAttributeをそもそも送らない。ただしSCIONと激しく競合。 |
| 数学・再現性・実装を両立 | **Orbit-GS** | COSAのRendererへほぼ影響なく組み込める。量子化予算とMLP重み込みのJoint R–Dが成立するかが勝負。 |
| 3DGS表現そのものの変更 | **SetCOSA** | Gaussianスロットを可変長Setに置換。Offset RateとRenderer Speedのトレードオフが最大障壁。 |

## 今回の設計見直しによる重要な変更

1. **Orbit-GS**：COSAの任意Feature座標変換は、エントロピーモデル／MLPが充分な表現能力を持ち完全最適化される理想条件では独立の改善要因にならない。したがって、Gaugeは学習パラメータ追加ではなく**量子化・量子化済み重み・確率モデル制約下での符号化座標選択**と定義する。MLP重みのFP16保存コスト・rounding effectsを含めて評価。
2. **ReCo-GS**：共有Primitiveという中心発想はSCIONにより既出。**Decoder-reconstructible partition、Prototype-bit amortization、Escape path、residual codebook + conditional probability**へ新規性を限定する。Stage AはCoordinatesをCOSAで復号したあと属性のみ予測し、Stage Bで座標削減へ拡張。
3. **SetCOSA**：GaussianのPermutation不変性から自動で`log2(K!)` bits得られるという主張を撤回。固定スロットのRendererは順序を持つので、そのままOffsetだけ並べ替えるのは不正。**Slot-free Renderer → deterministic local order → Tree/Deltas/direct codingを選択**とする。

## 何を「研究成果」と定義するか

### Research claim（達成した場合）
- Orbit：同一Rendering Networkの等価類の探索によって、同予算のCOSA + KLT + 強力Quantizerの比較を上回るR–D利得を、追加Decoder演算ほぼゼロで示す。
- ReCo：SCION型の共有辞書の利得を認めたうえで、COSA内の**条件付きResidualとモード切替**によって、単純な構造共有や直接Anchor Codingでは到達しない高PSNR R–D点を改善する。
- Set：K固定出力MLPから可変サイズGaussian集合へ転換し、同一品質で Offset+Mask の実符号長あるいはTotal Rateを削減し、許容可能なFPSを保つ。

### これなら撤退
- Orbit：追加学習COSA・KLT・SALVQとの同一予算比較で実Bitstream改善が消える。
- ReCo：Dictionary、Indices、Pose、Residualなどを含むNet Rateが直接COSAより高い領域が大半で、Escape Modeばかりになる。
- Set：Kが最大10程度のためTree Header＋Traversal costsが直接Gaussian Residualに勝てない。Slot-free RendererでPSNRやFPSが大幅悪化。

## 研究の論理階層

**L0 観測**：COSAの各Bitstream構成、条件付きResidualの共分散、Anchor群の類似性、スロット相関、Rendering sensitivity。

**L1 Oracle upper bound**：追加Side bitsを含むが学習なしで最適化した場合のRate理論差を測る。

**L2 Actual codec**：Decoderが知っている情報だけを使うモデルで実際の`.bin`を生成、解凍。

**L3 Full scene R–D**：複数Rate点・データセット・GPU・seedで比較。

**L4 Novelty**：先行研究との差分がArchitectureの名前ではなく、検証可能な新しい命題になっているかを査読者視点で再評価。

## 推奨プログラム

A. COSA 15K+30K整数版をまず再現。原論文の5動作点でBitstream, PSNR, SSIM, LPIPS, decode runtimeを保存。  
B. 数学プローブを3つ独立に実行（同梱`probes/`参照）。  
C. 最初は各手法のFloat版で1 scene×2 rates、次にInteger Bitstreamで2 scenes×3 rates。  
D. 成功した候補だけ全9 scenes×5 rates×2 seeds、さらにDeepBlending/Tanks&Templesを追加。  
E. ほとんど全ての強い比較手法が評価しているR–D点を再現し、Source/Config/Elapsed GPU-hoursも公開。

## 論文タイトル案

- Orbit-GS：**Render-Orbit Coding: Quantization-Optimal Reparameterization for Anchor-Based Gaussian Compression**
- ReCo-GS：**ReCo-GS: Rate–Distortion Optimal Residual Instancing for 3D Gaussian Splatting**
- SetCOSA：**SetCOSA: Slot-Free Gaussian Set Generation with Adaptive Geometry Coding**

※どれも仮題であり、既存同名作品の未発見を保証しない。3手法の全同時実装は研究資源を分散させる。重要なのは初期判定の後、最も仮説が生き残る1案へ集中すること。
