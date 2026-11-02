# SetCOSA：Slot-free Gaussian Set Generation & Hybrid Geometry Coding

**位置付け**：各Anchorから「10個の番号付きGaussian出力」を生成するCOSAの表現を、**可変個数・Permutation-equivariantなGaussian集合**へ置換する。局所点群符号化とRendering MLP設計を共同最適化。Offset符号長が真に減るかは未検証。

## 1. 根本の問題：Slotは符号化の自由度か？

COSA `renderer.generate_neural_gaussians` は`mlp_opacity` がK、`mlp_color`が3K、`mlp_cov`が7Kの固定出力。これらと `offset[:,k]`, `mask[:,k]` を同一slot kとして束ねてRendererへ流す。単純にOffsetだけMorton順へソートすると、**Color等の対応が崩壊**。Gaussian集合のPermutation不変性はこのRendererのパラメータ化では成立しない。

**厳密な無料対照群**：全Anchorで共通のPermutation `π`を適用し、Offset、Mask、Opacity/Color/Covariance MLPの最終層の出力ブロック、`offset_entropy`のmean/scale出力ブロックも同時に並べ替える。マスク符号化CDFのカテゴリIndex対応もPermutationで置換する。浮動演算（細かなrow memory order以外）でFunction等価。**しかし全Anchor共通のPermutationは新しい情報量を生み出すわけではない。** それ自体が圧縮率向上するならCOSA学習の最適化バイアスやIndex codingの影響を疑う。

**AnchorごとのPermutation**：そのままではMLP出力対応の再構成にPermutationの伝送が必要になる。これを避けるためにRendererを再設計する。

## 2. 提案Core：Slot-free Shared Anchor–Gaussian Decoder

入力：`anchor feature f_i`, `camera v_i`, quantized per-Gaussian offset `o_{i,k}`, anchor scaling `r_i, s_i`。まずAnchor共通の低次元Codeを計算：
\[
h_i=F_{anchor}(f_i,v_i, [d_i])\quad\text{(Anchorごと1回)}.
\]
個別Gaussian Head：
\[
g_{ik}=\phi(\hat o_{ik},\hat r_i,\hat s_i),\quad
(c_{ik},\alpha_{ik},q_{ik},u_{ik})=G_{head}(h_i,g_{ik}).
\]
`G_head` は全Gaussianで**同じパラメータ**を使用。`φ`はlow-dim Fourier/spline positional embeddingまたは2layer MLP。`G_head`はlow rank MLP; 稼働Gaussian数が可変でも出力できる。

**Permutation-equivariance**：全Anchorで同じ`h_i`とPointwise `G_head`を使うため、`o_{i,k}`の順番だけ変えるとGaussian属性も同じ順序で動き、集合として同一。`F_anchor`で10本を一括計算するCOSAより表現力が落ちる懸念がある。必要なら「一部のGaussianだけ」「Gaussianごとのtiny ID latent」を追加するが、IDはslotを再導入する可能性がある。設計第一案では禁止。

**Scene renderingの注意**：Gaussianとしての数学的集合はPermutation不変でも、実Rasterizerのfloating-point alpha compositingとソートのtieやカーネルAtomic順によってbitwiseレンダリング一致は保証されない。必要なのはRendering性能とPSNRの同等性。

## 3. CardinalityとMask

`K_i∈[0,K_max]` をContext `c_i`から categorical predictorでモデル化：
\[
p(K_i\mid c_i),\quad R_K=-\log_2p(K_i\mid c_i).
\]
`K_i=0`ならAnchorごと削除、必要に応じてAnchor pruning と統合。COSA現状では `mask∈{0,1}^{10}` をPattern CDFで符号化。SetCOSAは`K`とGeometric Orderingを符号化するため、Mask Patternの固定表が不要だが**自動的な大幅Bit削減ではない**。Mask CDFの数KiBが消えることだけを貢献としない。

`K`をGlobal histogramだけで符号化する対照群、および`p(K|c)`を持つモデルの両方と比較。可変個数でも`K_max`を増やすとGaussian数が増え品質が上がる場合がある。**同品質でのTotal Rate/FPS**を比較すべきで、Kを削っただけを成功としない。

## 4. Local geometry：3種類の符号化モードをR–D選択

COSAのOffsetはAnchorごと K×3 連続値、Position scaling rを使いCenter `p=x+exp(r)o`を生成。`o`の絶対RangeはAnchorにより変化する。SetCOSAでは固定Point count Kの小さな点群に対して、**Octreeが最善とは限らない**。

### Mode 0：Direct Gaussian coding

COSA `offset_entropy`と同等のGaussian entropy model。ただしslot-free Rendererに合わせたcanonical ordering (e.g. Morton) でモデルを再学習。最も低オーバーヘッドなFallback。

### Mode 1：Sorted delta (Morton/space-filling curve)

`o` を固定の量子化格子（たとえば局所cubeの `B=2^b`）へ写像して整数量子化、Morton順でソート。最初のPointのAbsolute cell IDと、後続の順序差分または軸方向のpredictive residualを符号化。DecoderはPoint count Kと最初の予測を既知。各Pointの差分は前Pointまでの**復号済み**値に条件付ける。Pointwise independent residualが必要なら並列性とのトレードオフ。

### Mode 2：Local occupancy tree + sub-cell residual

局所Grid上でOccupancy octree `T_i` をLevelごとに符号化。各セルに複数Pointが入れば`multiplicity`が必要。Leaf centerから元のOffsetへのResidualを符号化する。

分解：
\[
p(O_i\mid c_i)=p(K_i\mid c_i)p(m_i\mid K_i,c_i)p(T_i\mid K_i,m_i,c_i)p(E_i\mid T_i,m_i,c_i).
\]
ただしMode 0/1には `T` が無いので単一式ではなく、Mode mixture
\[
p(O_i\mid c_i)=\sum_{m=0}^2p(m\mid c_i)p(O_i\mid c_i,m)
\]
のように捉える。実符号化は先にMode `m`を送ってから当該構造を復号するので `R_m + R_{O|m}`を計上。

**Canonical Ordering**：Integer Quantization前の実数座標を用いてソートしてはならない。Decoderが再構成する「整数格子セル＋復号残差」だけで一意に計算できる順序・tie-breakを仕様にする。Distinct Gaussianが同一Leafにある場合、余分な局所序数またはResidual昇順を使う。Encode時のdiscrete tie-breakをDecoderが復元できなければEncoder-only side channelになる。

### Geometry lattice & header

局所Cubeの原点とスケールは `r_i`等、既復号属性から決定するか、HeaderにQuantized Rangeを送る。Adaptive per-Anchor CubeをEncoderだけで決めると失敗。`exp(r_i)`による位置変換が連続なので、実際のVoxel stepはPosition scalingに依存する。COSA独立のOffset coding scaleと異なるStepを使う場合はRate–Distortionを再調整。

**Occupancy treeのワーストケース**：K≲10では各Pointが別枝を辿りtree flagsを多数送る。Shared conditional priorがほぼ存在しなければDirectが最良。3モードからEncoderが`D+λ(R_mode+R_stream)`の最小を選び、実際のModeを符号化してDecoderへ伝える。

## 5. さらに新規性を強くする：Local set geometryとRenderingの共同設計

`K_i`は単なるビット数の関数ではない。Offset集合の配置がRendererで出せるColor/Geometryを制御する。DecoderをSlot-freeにすると、最適なGaussian位置分布も変わり得る。

`X_i={x_i+exp(r_i)o_{ik}}` のGeometry CodecによるRate `R_O`と、Appearance Headによる Rendering error は結合する：
\[
\min_{O_i,K_i,\theta} D_{render}(\{G_{head}(h_i,o_{ik})\})
+\lambda(R_K+R_O+R_f+R_z+R_\theta).
\]

**新しい自由度**：旧slotの`k`でしか表現できなかったGaussian役割を、Offsetによる連続条件付き関数で統一。Regionによって必要なGaussian数が大きく違う場合、Mask Patternではなく構造的に必要数を決められる可能性。

**Expressivity risk**：固定MLPのslot-specific weightsは離れたGaussianに全く異なるAppearanceを割り当てられる。Offsetが非常に近い2点にも別の属性が必要な場合、Shared Pointwise Headでは区別しにくい。この場合は、小さなPoint latent `a_{ik}`（各Gaussian数bit）を追加し、Rateに計上。その必要性が顕著ならSetCodecの利得は消える。

### Decoding compute

旧COSA：Anchorごとに3つのMLPを一度評価し、K個のGaussian出力。新SetCOSA：`F_anchor`は1度、`G_head`は `K_i`回。Depthwise/low-rank Headやバッチ実行で加速可能だが **追加演算ゼロとは言えない**。RTX GPUでFPSを比較し、K数・Head FLOPs・Memory bandwidthを報告。速度の低下が大きい場合は、CachingあるいはSmall Head化。

## 6. 学習戦略

**A0 保守的な直接モデル**：Rendererは変えず、Offsetをそのまま圧縮。符号長分解を確認する。

**A1 Slot-free Renderer 蒸留**：COSAのQuantized Anchor Feature / geometry固定。View samplingで元Rendererの `(positions, color, opacity, scaling, quaternion)`を教師にする。slot correspondenceは元COSAのslot IDが利用できるのでまず教師ありMatching不要。Direct Offset情報を共有Decoderで表現できるか検証。もし最初からPSNRが大幅低下するならこの研究は危険。

**A2 Geometry Codec Pilot**：Renderer fixedで `K_i`, Mode `m_i`, sorted delta/Tree/directそれぞれをモデル化。LossはGeometry quantization + Renderer Image Loss、Rateは仮定でなくActual bitsを後から検査。

**A3 End-to-end RD**：Feature, Offset, variable K, shared Heads, Entropy jointly optimize。Hard prune / K selectionにはST/Gumbel/soft maskを段階的に使用。最高・最低Rate点で安定して訓練できるかチェック。

**A4 Integer pipeline**：COSAのQATIntegerを拡張。Cardinality、Mode、Tree occupancy、Point residualを実符号化し、同じsymbol streamをDecoderへ。Renderer側のFP16と色・Opacity出力のbitwise一致を条件にしない。

## 7. Bitstream & decode order（SetCOSA）

```
Header: version, K_max, bounds rule, quant step, flags, model weights
Geometry Anchor Coordinates (COSA)
Anchor Latent (COSA)
Position Scaling, Gaussian Scaling, Anchor Features (COSA or modified)
Cardinality stream: K_i per anchor
Geometry mode stream: m_i per anchor
For each anchor in canonical order:
  - Mode0: active offset symbols (direct)
  - Mode1: sorted integer coordinate deltas + fine residual
  - Mode2: occupancy + multiplicity + residual
Slot-free renderer weights
```

順序を変える場合、Conditional Contextの依存を厳密に記述。特にOffsetの確率分布がPosition scalingに依存するので、`r_i`を先に復号。Anchor Featureは通常Offsetとは独立にContext符号化できるため、Featureの復号を先にしてもよいがどのバージョンもEncoder/Decoder一致が必要。

## 8. 最優先の実験とGo/No-Go

1. **Float rendering parity**：旧slot Renderer vs shared Head、同じGaussian数/Position/FeatureでPSNR/LPIPS/FPSを比較。ここで大幅低下したら実装を長引かせない。
2. **Slot relabel control**：全Anchor共通Permutationで出力と符号長が理想条件ではほぼ変わらないことを検証。Permutation節約 `log2 K!` の誤解を排除。
3. **Rate only**：Direct / Morton / Treeを実符号化し、Mask+Offsetのbytesの内訳を比較。`n_offsets=10`の小規模点群でTreeが負けるならAdaptive Modeが必要。
4. **Full R–D**：Shared Headの重み増加分、Cardinality / Mode side bytesを含む全Bitstreamで比較。
5. **Train budget and FPS**：品質が上がった理由がRenderer容量増加やGPU時間増加に過ぎない可能性を除外。

## 9. Top conferenceレベルの可能な貢献

- Slot-specific rendering as a source of representational redundancyを測定し、Anchor-local symmetryから変数長3DGSを再定義する。
- Hybrid adaptive codingで小KのOffset集合でも安定して効くLocal geometry codingを提案。
- Decoder-conditioned pointwise Gaussian attributesを高速かつ低Rateで生成するアーキテクチャを示す。

しかし、実験で効果が出なければ「Deep Setsの単純適用」以上の新規性にならない。点群圧縮・Set Decoderには広い先行研究があるため、表現原理だけでは不十分。最終的には**COSAとのR–D曲線、Decoder FPS、Total bytes**が決定する。
